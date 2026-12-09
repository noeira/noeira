"""`order.ordk` against a sequential reference, on synthetic worlds.

Each world is two stacked grids of vertices (8-neighbour stencils, 3 dofs a
vertex, the arm's NA dofs first) with a different set of contacts:
0. every top vertex on a triangle of the bottom grid;
1. none (two components);
2. half of them, and contacts of the arm on bottom triangles;
3. single vertices on the table (no coupling between the grids);
4. as 2, the arm on the bottom grid's far corner;
5. as 0, and the arm on the one vertex Cuthill-McKee starts from (so
   the last in the reversed order: the arm goes last).

The reference (`_ref_cm`) is Cuthill-McKee in its sequential form (a
queue; each vertex's unplaced neighbours appended by (degree, index)), with
the kernel's degree (Mtilde's distinct neighbours plus each contact's other
vertices), George and Liu's start and component order. The level-at-a-time
kernel must give the same positions and the same tile pattern, exactly,
with the arm first or last by the kernel's rule (the worlds take both).

    pixi run mojo build -I . tests/envs/towel/test_towel_order_kernel.mojo -o <bin>
    (on a Mac, whose threadgroup memory is 32 KB: -D NOEIRA_TOWEL_ORDER_VMAX=1024)
"""

from std.bit import pop_count
from max.gpu.host import DeviceContext
from noeira.envs.towel.gpu.order import ordk, TPBO, DEGMAX
from noeira.envs.towel.gpu import newton as nwm
from noeira.envs.towel.gpu import arm_rows as g5k

comptime PI = Pointer[Int32, MutAnyOrigin]
comptime NA = g5k.NA
comptime T = nwm.T


struct Scene(Movable):
    var na: Int  # bottom grid side
    var nb: Int  # top grid side
    var nvert: Int
    var nv: Int
    var np: Int
    var nbr: List[List[Int]]  # stencil neighbours (same grid), self excluded, ascending

    def __init__(out self, na: Int, nb: Int):
        self.na = na
        self.nb = nb
        self.nvert = na * na + nb * nb
        self.nv = NA + 3 * self.nvert
        self.np = (self.nv + T - 1) // T * T
        self.nbr = List[List[Int]]()
        for u in range(self.nvert):
            var s = na if u < na * na else nb
            var b0 = 0 if u < na * na else na * na
            var i = (u - b0) // s
            var j = (u - b0) % s
            var l = List[Int]()
            for di in range(-1, 2):
                for dj in range(-1, 2):
                    var ii = i + di
                    var jj = j + dj
                    if (di != 0 or dj != 0) and ii >= 0 and ii < s and jj >= 0 and jj < s:
                        l.append(b0 + ii * s + jj)
            # ascending
            for a in range(1, len(l)):
                var x = l[a]
                var b = a
                while b > 0 and l[b - 1] > x:
                    l[b] = l[b - 1]
                    b -= 1
                l[b] = x
            self.nbr.append(l^)

    def csr(self) -> Tuple[List[Int32], List[Int32]]:
        """Mtilde's pattern, both triangles, columns ascending."""
        var rp = List[Int32]()
        var col = List[Int32]()
        rp.append(0)
        for d in range(self.nv):
            if d < NA:
                for c in range(NA):
                    col.append(Int32(c))
            else:
                var u = (d - NA) // 3
                var vs = List[Int]()
                var inserted = False
                for q in range(len(self.nbr[u])):
                    var v = self.nbr[u][q]
                    if not inserted and v > u:
                        vs.append(u)
                        inserted = True
                    vs.append(v)
                if not inserted:
                    vs.append(u)
                for q in range(len(vs)):
                    for r in range(3):
                        col.append(Int32(NA + 3 * vs[q] + r))
            rp.append(Int32(len(col)))
        return (rp^, col^)

    def tri(self, i: Int, j: Int) -> List[Int]:
        """The bottom grid's triangle at (i, j) (i, j < na - 1)."""
        var a = i * self.na + j
        return [a, a + 1, a + self.na]

    def contacts(self, kind: Int) -> List[List[Int]]:
        """Each contact's support dofs, ascending."""
        var out = List[List[Int]]()
        var b0 = self.na * self.na
        for i in range(self.nb):
            for j in range(self.nb):
                var bi = i + (self.na - self.nb) // 2
                var bj = j + (self.na - self.nb) // 2
                if bi >= self.na - 1 or bj >= self.na - 1:
                    continue
                var vs = List[Int]()
                if kind == 0 or (kind >= 4 and (i + j) % 2 == 0) or (kind == 2 and (i + j) % 2 == 0):
                    vs.append(b0 + i * self.nb + j)
                    var t = self.tri(bi, bj)
                    for q in range(3):
                        vs.append(t[q])
                elif kind == 3:
                    vs.append(bi * self.na + bj)
                else:
                    continue
                out.append(_dofs(vs, False))
        if kind == 2:
            for k in range(3):
                var t = self.tri(k, k + 1)
                out.append(_dofs(t, True))
        if kind == 4:  # the arm on the bottom grid's far corner
            for k in range(3):
                var t = self.tri(self.na - 2 - k, self.na - 3 - k)
                out.append(_dofs(t, True))
        return out^


def _dofs(vs: List[Int], arm: Bool) -> List[Int]:
    var s = List[Int]()
    if arm:
        for d in range(NA):
            s.append(d)
    var v2 = vs.copy()
    for a in range(1, len(v2)):
        var x = v2[a]
        var b = a
        while b > 0 and v2[b - 1] > x:
            v2[b] = v2[b - 1]
            b -= 1
        v2[b] = x
    for q in range(len(v2)):
        for r in range(3):
            s.append(NA + 3 * v2[q] + r)
    return s^


def _ref_cm(sc: Scene, rp: List[Int32], col: List[Int32], con: List[List[Int]]) -> List[Int]:
    """Each vertex's place in the Cuthill-McKee order (not yet reversed)."""
    var nvert = sc.nvert
    var adj = List[List[Int]]()
    var deg = List[Int](length=nvert, fill=0)
    for u in range(nvert):
        adj.append(sc.nbr[u].copy())
        deg[u] = len(sc.nbr[u])
    for c in range(len(con)):
        var vs = List[Int]()
        for a in range(len(con[c])):
            var d = con[c][a]
            if d >= NA:
                var u = (d - NA) // 3
                if len(vs) == 0 or vs[len(vs) - 1] != u:
                    vs.append(u)
        for a in range(len(vs)):
            deg[vs[a]] += len(vs) - 1
            for b in range(len(vs)):
                if a != b:
                    adj[vs[a]].append(vs[b])
    for u in range(nvert):
        deg[u] = min(deg[u], DEGMAX)
    var cmp = List[Int](length=nvert, fill=-1)
    var placed = 0
    var dist = List[Int](length=nvert, fill=-1)
    while placed < nvert:
        var start = -1
        for u in range(nvert):
            if cmp[u] < 0 and (start < 0 or deg[u] < deg[start]):
                start = u
        var depth = -1
        while True:
            for u in range(nvert):
                if cmp[u] < 0:
                    dist[u] = -1
            dist[start] = 0
            var q: List[Int] = [start]
            var h = 0
            var lv = 0
            while h < len(q):
                var u = q[h]
                h += 1
                for k in range(len(adj[u])):
                    var v = adj[u][k]
                    if cmp[v] < 0 and dist[v] < 0:
                        dist[v] = dist[u] + 1
                        lv = max(lv, dist[v])
                        q.append(v)
            if lv <= depth:
                break
            depth = lv
            var nx = -1
            for u in range(nvert):
                if cmp[u] < 0 and dist[u] == lv and (nx < 0 or deg[u] < deg[nx]):
                    nx = u
            start = nx
        # sequential CM: a queue; each vertex's unplaced neighbours by (degree, index)
        var order: List[Int] = [start]
        cmp[start] = placed
        var h2 = 0
        while h2 < len(order):
            var u = order[h2]
            h2 += 1
            var nb = List[Int]()
            for k in range(len(adj[u])):
                var v = adj[u][k]
                if cmp[v] < 0 and dist[v] >= 0:
                    var dup = False
                    for e in range(len(nb)):
                        if nb[e] == v:
                            dup = True
                    if not dup:
                        nb.append(v)
            for a in range(1, len(nb)):
                var x = nb[a]
                var b = a
                while b > 0 and (deg[nb[b - 1]] > deg[x] or (deg[nb[b - 1]] == deg[x] and nb[b - 1] > x)):
                    nb[b] = nb[b - 1]
                    b -= 1
                nb[b] = x
            for a in range(len(nb)):
                cmp[nb[a]] = placed + len(order)
                order.append(nb[a])
        placed += len(order)
    return cmp^


def _pattern(pos: List[Int], rp: List[Int32], col: List[Int32], nv: Int, np: Int) -> List[UInt32]:
    var ntl = np // T
    var nwd = (ntl + 31) // 32
    var w = List[UInt32](length=ntl * nwd, fill=0)
    for j in range(ntl):
        w[j * nwd + j // 32] |= UInt32(1) << UInt32(j % 32)
    for r in range(nv):
        for p in range(Int(rp[r]), Int(rp[r + 1])):
            var pr = pos[r]
            var pc = pos[Int(col[p])]
            if pc <= pr:
                var i = pr // T
                var j = pc // T
                w[j * nwd + i // 32] |= UInt32(1) << UInt32(i % 32)
    return w^


def _factor_cost(pos: List[Int], rp: List[Int32], col: List[Int32], con: List[List[Int]], nv: Int, np: Int) -> Int:
    """A tile Cholesky's tile updates (the sum over tile columns of their
    rows squared) for Mtilde plus the contacts' blocks, fill included."""
    var ntl = np // T
    var m = List[Bool](length=ntl * ntl, fill=False)
    for j in range(ntl):
        m[j * ntl + j] = True
    for r in range(nv):
        for p in range(Int(rp[r]), Int(rp[r + 1])):
            var a = pos[r] // T
            var b = pos[Int(col[p])] // T
            m[max(a, b) * ntl + min(a, b)] = True
    for c in range(len(con)):
        for x in range(len(con[c])):
            for y in range(len(con[c])):
                var a = pos[con[c][x]] // T
                var b = pos[con[c][y]] // T
                m[max(a, b) * ntl + min(a, b)] = True
    for k in range(ntl):
        for i in range(k + 1, ntl):
            if not m[i * ntl + k]:
                continue
            for j in range(k + 1, i + 1):
                if m[j * ntl + k]:
                    m[i * ntl + j] = True
    var cost = 0
    for j in range(ntl):
        var n = 0
        for i in range(j, ntl):
            if m[i * ntl + j]:
                n += 1
        cost += n * n
    return cost


def main() raises:
    var sc = Scene(12, 8)
    var cs = sc.csr()
    var rp = cs[0].copy()
    var col = cs[1].copy()
    var nkinds = 6
    var mc = 0
    var cons = List[List[List[Int]]]()
    for k in range(nkinds - 1):
        cons.append(sc.contacts(k))
        mc = max(mc, len(cons[k]))
    # world 5: a one-vertex contact adds no edge and no degree, so the order
    # is world 0's; the arm holds that order's first vertex
    var cm0 = _ref_cm(sc, rp, col, cons[0])
    var u0 = 0
    for u in range(sc.nvert):
        if cm0[u] == 0:
            u0 = u
    var c5 = sc.contacts(0)
    var one: List[Int] = [u0]
    c5.append(_dofs(one, True))
    cons.append(c5^)
    mc = max(mc, len(cons[nkinds - 1]))
    var l = nwm.nl_of(Int64(sc.np), Int64(len(col)), Int64(mc))
    var pib = l.pib()
    var h = List[Int32](length=nkinds * pib, fill=0)
    for w in range(nkinds):
        var io = w * pib
        h[io + 0] = Int32(sc.nv)
        h[io + 1] = Int32(len(cons[w]))
        for r in range(sc.np + 1):
            h[io + l.i_rp() + r] = rp[min(r, sc.nv)]
        for p in range(len(col)):
            h[io + l.i_col() + p] = col[p]
        for c in range(len(cons[w])):
            h[io + l.i_nsup() + c] = Int32(len(cons[w][c]))
            for a in range(len(cons[w][c])):
                h[io + l.i_sup() + c * nwm.SUP + a] = Int32(cons[w][c][a])
        for d in range(sc.np):
            h[io + l.i_pos() + d] = Int32(d)
    var ctx = DeviceContext()
    var buf = ctx.enqueue_create_buffer[DType.int32](nkinds * pib)
    with buf.map_to_host() as hb:
        for k in range(nkinds * pib):
            hb[k] = h[k]
    ctx.enqueue_function[ordk](rebind[PI](buf.unsafe_ptr()), Int64(sc.np), Int64(len(col)), Int64(mc),
                               grid_dim=nkinds, block_dim=TPBO)
    ctx.synchronize()
    var fails = 0
    var nlast = 0
    with buf.map_to_host() as hb:
        for w in range(nkinds):
            var io = w * pib
            var cmp = _ref_cm(sc, rp, col, cons[w])
            # the arm last when its contacts' vertices are nearer the order's end
            var klo = -1
            var khi = -1
            for c in range(len(cons[w])):
                if cons[w][c][0] < NA:
                    for a in range(len(cons[w][c])):
                        var d = cons[w][c][a]
                        if d >= NA:
                            var k = sc.nvert - 1 - cmp[(d - NA) // 3]
                            klo = k if klo < 0 else min(klo, k)
                            khi = max(khi, k)
            var armlast = klo >= 0 and sc.nvert - 1 - klo < khi
            var vb = 0 if armlast else NA
            var ab = 3 * sc.nvert if armlast else 0
            var pos = List[Int](length=sc.np, fill=0)
            for d in range(sc.np):
                pos[d] = d
            for a in range(NA):
                pos[a] = ab + a
            for u in range(sc.nvert):
                for r in range(3):
                    pos[NA + 3 * u + r] = vb + 3 * (sc.nvert - 1 - cmp[u]) + r
            var bad = 0
            for d in range(sc.np):
                if Int(hb[io + l.i_pos() + d]) != pos[d]:
                    if bad < 5:
                        print("  world", w, "dof", d, "position", hb[io + l.i_pos() + d], "reference", pos[d])
                    bad += 1
            var pat = _pattern(pos, rp, col, sc.nv, sc.np)
            var badb = 0
            for k in range(len(pat)):
                if UInt32(Int(hb[io + l.i_bits() + k]) & 0xFFFFFFFF) != pat[k]:
                    badb += 1
            var ident = List[Int](length=sc.np, fill=0)
            for d in range(sc.np):
                ident[d] = d
            var pat0 = _pattern(ident, rp, col, sc.nv, sc.np)
            var n0 = 0
            var n1 = 0
            for k in range(len(pat)):
                n0 += Int(pop_count(pat0[k]))
                n1 += Int(pop_count(pat[k]))
            print("world", w, "contacts", len(cons[w]), "| arm", "last" if armlast else "first", "(its contacts' vertices at", klo, "..", khi, "of", sc.nvert, ") | positions differing", bad, "| pattern words differing", badb,
                  "| scene tiles, model order", n0, "this order", n1, "| factor cost (Mtilde + contacts, fill), model order",
                  _factor_cost(ident, rp, col, cons[w], sc.nv, sc.np), "this order", _factor_cost(pos, rp, col, cons[w], sc.nv, sc.np))
            if bad != 0 or badb != 0:
                fails += 1
            if armlast:
                nlast += 1
    if nlast == 0 or nlast == nkinds:
        raise Error("test_towel_order_kernel: the arm was " + ("last" if nlast else "first") + " in every world: one branch untested")
    if fails != 0:
        raise Error("test_towel_order_kernel: " + String(fails) + " worlds differ")
    print("test_towel_order_kernel: ALL PASS")
