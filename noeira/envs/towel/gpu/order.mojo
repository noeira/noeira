"""A per-world order for Newton's H on scenes of several towels (`ordk`).

`tables.dof_positions` orders the free vertices once, in reverse
Cuthill-McKee (RCM) order of Mtilde's pattern. On one towel that is as
good as an order rebuilt every step from the contacts (D0's fold in
MuJoCo, a tile Cholesky's tile updates: 244 both). On two stacked towels
the contacts between them decide the fill, and an order rebuilt from them
needs about 3x fewer tile updates than the model's order (D0 with a 9x9
towel on it: 647 against 2162 along the fold; 10x10 with 7x7: 171 against
513). An order up to 25 steps old loses about 2 %; one made before the
towels touch fills more than the model's order.

`ordk`, one block a world, after `packk`: RCM of the graph whose vertices
are the free vertices (dofs NA + 3u..+2) and whose edges are Mtilde's and
those of every packed contact's support. It writes the world's positions
(`newton.NL.i_pos`) and its scene's tile pattern in them
(`newton.NL.i_bits`); Newton reads both.

- Degree: Mtilde's distinct neighbours (row NA + 3u), plus, for each
  contact on u, its other vertices (repeats counted). In Python this
  approximation orders as well as the exact degree.
- Each component in turn, from George and Liu's pseudo-peripheral vertex
  (the least-degree vertex, then the least-degree vertex of the deepest
  BFS level while the depth grows), as `tables.dof_positions`.
- Cuthill-McKee one BFS level at a time: an unplaced neighbour v of the
  level takes the key (its first parent's place, its degree, v), the
  least over its parents (`Atomic.min`), and the level is sorted by key.
  This is the sequential Cuthill-McKee's order exactly.
- The arm's NA dofs go first, or last when the vertices its contacts
  hold are nearer the order's end (their least distance to it smaller
  than their greatest position). Newton fills H by tiles, not by dofs:
  the arm's tile couples every tile holding one of those vertices, then
  the fill joins them all. On the device's own problems (10x10 with 7x7 at
  the bench's states, dumped from the device) the solve's tiles held 70
  -> 49 and folding 62 -> 38 with the arm last; on D0 alone the arm is
  best first (RCM ends at the grasped corner's side there).
- The pattern: thread j builds tile column j's words alone (Mtilde is
  stored with both triangles), so no atomics there.

The env launches it for several shells only, every TOWEL_DYN_ORDER
physics steps (config; 10 by default, 0 never). The kernel matches a
sequential reference on synthetic worlds (`tests/envs/towel/
test_towel_order_kernel.mojo`, Apple GPU and RTX 5090).

Measured (RTX 5090, float32, `benchmarks/bench_towel_gpu_env.mojo fs=1`,
world-steps/s at 1024 worlds, the model's order -> this one every 10
steps; 4096 worlds alike):
- D0 with a 9x9 towel on it: rest 12.7k -> 14.0k, held 15.5k -> 21.8k,
  folding 10.7k -> 11.4k;
- 10x10 with 7x7: rest 54.3k -> 57.3k, held 54.3k -> 67.0k, folding
  73.0k -> 79.3k.
Every step instead of 10: the kernel cost more than it saved at rest
(D0 with 9x9: 13 ms a step at 1024 worlds, Newton 23.5 -> 15 ms). With
the arm always first: 10x10 with 7x7 folding fell to 67.7k.
"""

from std.atomic import Atomic
from std.sys import get_defined_int
from std.memory import stack_allocation
from max.gpu import thread_idx, block_idx
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from max.gpu.primitives import warp

from . import newton as nwm
from . import arm_rows as g5k

comptime PI = Pointer[Int32, MutAnyOrigin]
comptime SHI = Pointer[Int32, MutAnyOrigin, address_space=AddressSpace.SHARED]
comptime TPBO = 256
comptime NWO = TPBO // 32
# the free vertices a world may have (5 shared arrays of them: 40 KB; Metal
# allows 32, so its test builds with -D NOEIRA_TOWEL_ORDER_VMAX=1024)
comptime VMAX = get_defined_int["NOEIRA_TOWEL_ORDER_VMAX", nwm.NTLMAX * nwm.T // 3]()
comptime INF = Int32(0x7FFFFFFF)
comptime DEGMAX = 511  # a degree, clamped, in a key's 9 bits
comptime T = nwm.T
comptime NA = g5k.NA


@always_inline
def _cvert(pi: PI, base: Int, a: Int) -> Int:
    """The vertex of a contact's support dof a (the support at pi[base..]),
    or -1: an arm dof, or the vertex of dof a-1 again (the support is
    ascending, `arm_rows`, so a vertex's dofs are together)."""
    var d = Int(pi[unsafe_offset=base + a])
    if d < NA:
        return -1
    var u = (d - NA) // 3
    if a > 0:
        var e = Int(pi[unsafe_offset=base + a - 1])
        if e >= NA and (e - NA) // 3 == u:
            return -1
    return u


@always_inline
def _bscan(x: Int32, wsum: SHI, tid: Int) -> Tuple[Int32, Int32]:
    """The block's exclusive prefix sum of x and its total (every thread)."""
    var lane = tid % 32
    var wp = tid // 32
    var s = x
    var d = 1
    while d < 32:
        var t = warp.shuffle_idx(s, UInt32(max(lane - d, 0)))
        if lane >= d:
            s += t
        d *= 2
    if lane == 31:
        wsum[unsafe_offset=wp] = s
    barrier()
    var off = Int32(0)
    var tot = Int32(0)
    for q in range(NWO):
        var v = wsum[unsafe_offset=q]
        if q < wp:
            off += v
        tot += v
    barrier()
    return (off + s - x, tot)


def ordk(pi: PI, np_: Int64, mtcap_: Int64, mc_: Int64):
    """World block_idx.x's positions and pattern (the module's docstring)."""
    var l = nwm.nl_of(np_, mtcap_, mc_)
    var io = block_idx.x * l.pib()
    var tid = thread_idx.x
    var nv = Int(pi[unsafe_offset=io + 0])
    var nc = Int(pi[unsafe_offset=io + 1])
    var nvert = (nv - NA) // 3
    if nvert <= 0 or nvert > VMAX:
        return
    var deg = rebind[SHI](stack_allocation[VMAX, Int32, address_space=AddressSpace.SHARED]())
    var dist = rebind[SHI](stack_allocation[VMAX, Int32, address_space=AddressSpace.SHARED]())
    var cmp = rebind[SHI](stack_allocation[VMAX, Int32, address_space=AddressSpace.SHARED]())
    var order = rebind[SHI](stack_allocation[VMAX, Int32, address_space=AddressSpace.SHARED]())
    var key = rebind[SHI](stack_allocation[VMAX, Int32, address_space=AddressSpace.SHARED]())
    var wsum = rebind[SHI](stack_allocation[NWO, Int32, address_space=AddressSpace.SHARED]())
    var sc = rebind[SHI](stack_allocation[4, Int32, address_space=AddressSpace.SHARED]())
    var rp = io + l.i_rp()
    var cl = io + l.i_col()

    # degrees: Mtilde's distinct neighbours (columns ascending), then the contacts'
    var u = tid
    while u < nvert:
        var d0 = NA + 3 * u
        var n = 0
        var last = -1
        for p in range(Int(pi[unsafe_offset=rp + d0]), Int(pi[unsafe_offset=rp + d0 + 1])):
            var c = Int(pi[unsafe_offset=cl + p])
            if c < NA:
                continue
            var v = (c - NA) // 3
            if v != u and v != last:
                n += 1
            last = v
        deg[unsafe_offset=u] = Int32(n)
        cmp[unsafe_offset=u] = -1
        key[unsafe_offset=u] = INF
        u += TPBO
    barrier()
    var c = tid
    while c < nc:
        var base = io + l.i_sup() + c * nwm.SUP
        var ns = Int(pi[unsafe_offset=io + l.i_nsup() + c])
        var k = 0
        for a in range(ns):
            if _cvert(pi, base, a) >= 0:
                k += 1
        if k > 1:
            for a in range(ns):
                var v = _cvert(pi, base, a)
                if v >= 0:
                    _ = Atomic.fetch_add(deg.unsafe_offset(v), Int32(k - 1))
        c += TPBO
    barrier()
    u = tid
    while u < nvert:
        deg[unsafe_offset=u] = min(deg[unsafe_offset=u], Int32(DEGMAX))
        u += TPBO
    barrier()

    var placed = 0
    while placed < nvert:
        # the component's least-degree vertex (key deg << 11 | u)
        if tid == 0:
            sc[unsafe_offset=0] = INF
        barrier()
        u = tid
        while u < nvert:
            if cmp[unsafe_offset=u] < 0:
                Atomic.min(sc.unsafe_offset(0), (deg[unsafe_offset=u] << 11) | Int32(u))
            u += TPBO
        barrier()
        var start = Int(sc[unsafe_offset=0] & 0x7FF)
        barrier()
        # George-Liu: BFS over the unplaced from start, while the depth grows
        var depth = -1
        for _it in range(nvert):
            u = tid
            while u < nvert:
                if cmp[unsafe_offset=u] < 0:
                    dist[unsafe_offset=u] = -1
                u += TPBO
            barrier()
            if tid == 0:
                dist[unsafe_offset=start] = 0
            barrier()
            var lv = 0
            while True:
                if tid == 0:
                    sc[unsafe_offset=1] = 0
                barrier()
                u = tid
                while u < nvert:
                    if dist[unsafe_offset=u] == Int32(lv) and cmp[unsafe_offset=u] < 0:
                        var d0 = NA + 3 * u
                        for p in range(Int(pi[unsafe_offset=rp + d0]), Int(pi[unsafe_offset=rp + d0 + 1])):
                            var cc = Int(pi[unsafe_offset=cl + p])
                            if cc >= NA:
                                var v = (cc - NA) // 3
                                if dist[unsafe_offset=v] < 0 and cmp[unsafe_offset=v] < 0:
                                    dist[unsafe_offset=v] = Int32(lv + 1)
                                    sc[unsafe_offset=1] = 1
                    u += TPBO
                c = tid
                while c < nc:
                    var base = io + l.i_sup() + c * nwm.SUP
                    var ns = Int(pi[unsafe_offset=io + l.i_nsup() + c])
                    var hit = False
                    for a in range(ns):
                        var v = _cvert(pi, base, a)
                        if v >= 0 and dist[unsafe_offset=v] == Int32(lv) and cmp[unsafe_offset=v] < 0:
                            hit = True
                    if hit:
                        for a in range(ns):
                            var v = _cvert(pi, base, a)
                            if v >= 0 and dist[unsafe_offset=v] < 0 and cmp[unsafe_offset=v] < 0:
                                dist[unsafe_offset=v] = Int32(lv + 1)
                                sc[unsafe_offset=1] = 1
                    c += TPBO
                barrier()
                var more = sc[unsafe_offset=1] != 0
                barrier()
                if not more:
                    break
                lv += 1
            if lv <= depth:
                break
            depth = lv
            if tid == 0:
                sc[unsafe_offset=0] = INF
            barrier()
            u = tid
            while u < nvert:
                if cmp[unsafe_offset=u] < 0 and dist[unsafe_offset=u] == Int32(lv):
                    Atomic.min(sc.unsafe_offset(0), (deg[unsafe_offset=u] << 11) | Int32(u))
                u += TPBO
            barrier()
            start = Int(sc[unsafe_offset=0] & 0x7FF)
            barrier()
        # the component is dist >= 0 among the unplaced (the last BFS: from
        # the start or from the vertex it moved away from; the same set)

        # Cuthill-McKee, a level at a time
        if tid == 0:
            cmp[unsafe_offset=start] = Int32(placed)
            order[unsafe_offset=placed] = Int32(start)
        barrier()
        var lo = placed
        var hi = placed + 1
        while lo < hi:
            # claims: key (parent's place << 20 | degree << 11 | v), least wins
            u = tid
            while u < nvert:
                var pu = Int(cmp[unsafe_offset=u])
                if pu >= lo and pu < hi:
                    var d0 = NA + 3 * u
                    for p in range(Int(pi[unsafe_offset=rp + d0]), Int(pi[unsafe_offset=rp + d0 + 1])):
                        var cc = Int(pi[unsafe_offset=cl + p])
                        if cc >= NA:
                            var v = (cc - NA) // 3
                            if cmp[unsafe_offset=v] < 0 and dist[unsafe_offset=v] >= 0:
                                Atomic.min(key.unsafe_offset(v), (Int32(pu) << 20) | (deg[unsafe_offset=v] << 11) | Int32(v))
                u += TPBO
            c = tid
            while c < nc:
                var base = io + l.i_sup() + c * nwm.SUP
                var ns = Int(pi[unsafe_offset=io + l.i_nsup() + c])
                var pmin = -1
                for a in range(ns):
                    var v = _cvert(pi, base, a)
                    if v >= 0:
                        var pv = Int(cmp[unsafe_offset=v])
                        if pv >= lo and pv < hi and (pmin < 0 or pv < pmin):
                            pmin = pv
                if pmin >= 0:
                    for a in range(ns):
                        var v = _cvert(pi, base, a)
                        if v >= 0 and cmp[unsafe_offset=v] < 0 and dist[unsafe_offset=v] >= 0:
                            Atomic.min(key.unsafe_offset(v), (Int32(pmin) << 20) | (deg[unsafe_offset=v] << 11) | Int32(v))
                c += TPBO
            barrier()
            # the claimed, compacted after hi in vertex order: thread t takes
            # the vertices t*ch.. (ch = ceil(nvert / TPBO))
            var ch = (nvert + TPBO - 1) // TPBO
            var v0 = min(nvert, tid * ch)
            var v1 = min(nvert, v0 + ch)
            var cnt = Int32(0)
            for v in range(v0, v1):
                if key[unsafe_offset=v] != INF:
                    cnt += 1
            var sc2 = _bscan(cnt, wsum, tid)
            var at = hi + Int(sc2[0])
            var w = Int(sc2[1])
            for v in range(v0, v1):
                if key[unsafe_offset=v] != INF:
                    order[unsafe_offset=at] = Int32(v)
                    at += 1
            barrier()
            # their ranks by key, kept in dist (>= 0: still the component's)
            var i = tid
            while i < w:
                var v = Int(order[unsafe_offset=hi + i])
                var kv = key[unsafe_offset=v]
                var r = 0
                for j in range(w):
                    if key[unsafe_offset=Int(order[unsafe_offset=hi + j])] < kv:
                        r += 1
                dist[unsafe_offset=v] = Int32(r)
                i += TPBO
            barrier()
            i = tid
            while i < w:
                var v = Int(order[unsafe_offset=hi + i])
                cmp[unsafe_offset=v] = Int32(hi) + dist[unsafe_offset=v]
                i += TPBO
            barrier()
            u = tid
            while u < nvert:
                var pu = Int(cmp[unsafe_offset=u])
                if pu >= hi and pu < hi + w:
                    order[unsafe_offset=pu] = Int32(u)
                    key[unsafe_offset=u] = INF
                u += TPBO
            barrier()
            lo = hi
            hi += w
        placed = hi

    # the arm at the end of the order nearer the vertices its contacts hold
    # (H's fill is by tiles: the arm's tile couples every tile of those)
    if tid == 0:
        sc[unsafe_offset=2] = INF
        sc[unsafe_offset=3] = INF
    barrier()
    c = tid
    while c < nc:
        var base = io + l.i_sup() + c * nwm.SUP
        var ns = Int(pi[unsafe_offset=io + l.i_nsup() + c])
        if ns > 0 and Int(pi[unsafe_offset=base]) < NA:
            for a in range(ns):
                var v = _cvert(pi, base, a)
                if v >= 0:
                    var k = Int32(nvert - 1) - cmp[unsafe_offset=v]
                    Atomic.min(sc.unsafe_offset(2), k)
                    Atomic.min(sc.unsafe_offset(3), -k)
        c += TPBO
    barrier()
    var klo = Int(sc[unsafe_offset=2])
    var khi = -Int(sc[unsafe_offset=3])
    var armlast = klo != Int(INF) and nvert - 1 - klo < khi
    var vb = 0 if armlast else NA  # the vertices' first position
    var ab = 3 * nvert if armlast else 0  # the arm's
    # the positions: the order reversed, a vertex's 3 dofs together
    u = tid
    while u < nvert:
        var k = nvert - 1 - Int(cmp[unsafe_offset=u])
        for r in range(3):
            pi[unsafe_offset=io + l.i_pos() + NA + 3 * u + r] = Int32(vb + 3 * k + r)
        u += TPBO
    if tid < NA:
        pi[unsafe_offset=io + l.i_pos() + tid] = Int32(ab + tid)
    barrier()
    # the scene's pattern in them: tile column j's words, by thread j. Mtilde
    # holds both triangles, so column P's rows are the row of P's dof.
    var nwd = l.nw()
    var j = tid
    while j < l.ntl:
        var words = SIMD[DType.uint32, 8](0)  # nwd <= NWMAX = 6
        words[j // 32] |= UInt32(1) << UInt32(j % 32)
        for pp in range(j * T, min((j + 1) * T, nv)):
            var dof: Int
            if pp >= ab and pp < ab + NA:
                dof = pp - ab
            else:
                var kk = (pp - vb) // 3
                dof = NA + 3 * Int(order[unsafe_offset=nvert - 1 - kk]) + (pp - vb) % 3
            for p in range(Int(pi[unsafe_offset=rp + dof]), Int(pi[unsafe_offset=rp + dof + 1])):
                var cc = Int(pi[unsafe_offset=cl + p])
                var pr = Int(pi[unsafe_offset=io + l.i_pos() + cc])
                if pr >= pp:
                    var ti = pr // T
                    words[ti // 32] |= UInt32(1) << UInt32(ti % 32)
        for q in range(nwd):
            pi[unsafe_offset=io + l.i_bits() + j * nwd + q] = Int32(Int(words[q]) - (1 << 32) if Int(words[q]) >= (1 << 31) else Int(words[q]))
        j += TPBO
