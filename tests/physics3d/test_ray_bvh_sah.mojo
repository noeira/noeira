"""The SAH tree, the median tree and the caller's cut must not move a mesh ray's answer.

    pixi run mojo run -I . tests/physics3d/test_ray_bvh_sah.mojo

`parser/mesh_bvh_build.mojo` builds two trees over the same triangles — the
reference's median split (`sah=False`) and a binned-SAH split (the default) —
and `ray/mesh.mojo::ray_mesh_bvh` now takes `tcut`, the caller's best hit, and
breaks exact ties by triangle index. `test_ray_bvh_matches_linear.mojo` gates
the default tree through the renderer on a small scene; this file gates the
three changes ONE BY ONE, on the ray routine itself, against the linear sweep
`ray_mesh`, on real meshes — including one of the SO-101 arm's STLs (28k
triangles), the part the SAH was written for.

WHAT IS ASSERTED:

1. SAH tree == median tree, BIT FOR BIT, on `t`, the triangle, the normal and
   the barycentrics, for every ray. Both go through `_walk`, one call that is
   not inlined, so the two run the same instructions and a difference is the
   tree's. This is also what holds that the walk HAS a tie rule: drop it and
   the two trees return different faces of a shared vertex.
2. With `tcut`, against the same walk uncut, bit for bit: at the hit's own
   distance it must MISS (`ray_model` keeps the earlier geom on a tie), just
   beyond it must return the uncut answer, at half of it must MISS, and a
   miss stays a miss.
3. The walk AND the linear sweep `ray_mesh`, each against a float64 sweep
   written in this file (`_oracle`: its own basis, its own inside test).
   With `slack = K_TOL * eps32 * dmax`, `dmax` the distance from the ray's
   origin to the triangle's farthest vertex, an answer is admitted iff
   - a hit's triangle is one the ray passes through or within `slack` of
     (measured in the plane normal to the ray), its `t` is that triangle's
     plane distance, its barycentrics and normal are that triangle's, each
     to `slack` once scaled by its own conditioning (the ray's incidence,
     the projected triangle's smallest altitude, the angle of its edges),
     and no triangle the ray CLEARLY hits (deeper than `slack` inside) is
     nearer;
   - a miss has no clearly hit triangle at all.

WHY ITEM 3 IS NOT BIT EQUALITY WITH THE SWEEP ANY MORE. It was, on the
argument that both legs run the same `ray_triangle` on the same triangle.
`ray_triangle` is inlined into each, and since the TileTensor refactor of
19 Oct 2026 (green at `ec5555812`, red at `9e5ad6ca2`) the two copies are not
the same instructions: 404 of the 4500 rays differ. Measured on 30 Nov 2026,
every one of them is rounding:
- 337 return the same triangle at the same distance and differ in the
  barycentrics (by up to 5.1e-4 on a thin triangle, 0.7 `eps32 * dmax` once
  scaled);
- 67 are aimed EXACTLY AT A VERTEX, where each copy decides on its own which
  of the triangles around it the ray is inside: 28 return another triangle
  at the same distance, 10 another triangle at another distance (in 3 of
  them one leg misses every triangle at the vertex and returns the mesh's
  far side), 29 are a hit against a miss. The winner of each is within 0.24
  `eps32 * dmax` of its triangle, and no ray has a clearly hit triangle
  nearer than either answer.
Over all 4500 rays the worst scaled errors are 0.27 (edge), 1.65 (`t`),
1.12 (barycentrics) and 0.97 (normal) against `K_TOL = 16`; a wrong traversal
is off by thousands (the far side of the mesh instead of the near one).

⚠ WHAT ITEM 3 NO LONGER SAYS, AND WHAT SAYS IT INSTEAD: that on a tie the walk
returns the SWEEP's triangle. At a vertex the two copies do not see the same
ties. `test_an_exact_tie_goes_to_the_lower_index` holds the rule's DIRECTION
on a mesh whose triangles are each stored three times: copies of one triangle
tie exactly in any arithmetic, and the walk (both trees) and the sweep must
all return the first copy.

WHAT KEEPS IT FROM BEING VACUOUS:

- a third of the rays are aimed EXACTLY AT A VERTEX, where several triangles
  meet at one distance: the tie rule must be exercised (`ties > 0`), or
  item 1 says nothing about ties;
- the two trees must DIFFER (a builder that ignored `sah` passes item 1);
- a share of the rays must hit, and a third start INSIDE the mesh's box
  (the `tmin` clamp at 0);
- a share of the rays must have a CLEAR winner (`clear > total // 4`): on
  those item 3 has no slack to hide a wrong traversal in.
"""

from std.math import sqrt
from std.testing import assert_true, assert_equal, TestSuite
from std.time import perf_counter_ns
from layout import TileTensor, TensorLayout

from noeira.math3d import Vec3 as Vec3Generic, Quat as QuatGeneric
from noeira.physics3d.fields import DYN1, rl1
from noeira.physics3d.gpu.constants import MESH_ARENA_RECORD
from noeira.physics3d.parser.mesh_bvh_build import build_mesh_bvh
from noeira.physics3d.ray import ray_mesh, ray_mesh_bvh
from noeira.physics3d.ray.mesh import MeshHit
from noeira.render.stl_loader import load_stl

comptime DT = DType.float32
comptime Vec3 = Vec3Generic[DT]
comptime Quat = QuatGeneric[DT]
comptime D64 = DType.float64
comptime V64 = Vec3Generic[D64]
comptime EPS32: Float64 = 1.1920928955078125e-07
comptime K_TOL: Float64 = 16.0
"""Item 3's slack is `K_TOL * EPS32 * dmax`; the worst measured is 1.65."""
comptime NRAY = 1500
"""Per mesh, split in thirds: aimed into the box, aimed at a vertex, from
inside the box in a random direction."""


struct Lcg(Movable):
    var s: UInt64

    def __init__(out self, seed: UInt64):
        self.s = seed

    def u(mut self) -> Float64:
        self.s = self.s * 6364136223846793005 + 1442695040888963407
        return Float64(self.s >> 11) / Float64(UInt64(1) << 53)

    def sym(mut self, a: Float64) -> Float64:
        return (2.0 * self.u() - 1.0) * a


struct Soup(Movable):
    """Every mesh's triangles, nine floats each, end to end — the arena's
    triangle region — with each mesh's window, box and vertex list."""

    var tri: List[Scalar[DT]]
    var triadr: List[Int]
    var trinum: List[Int]
    var half: List[Vec3]
    var names: List[String]

    def __init__(out self, paths: List[String]) raises:
        self.tri = List[Scalar[DT]]()
        self.triadr = List[Int]()
        self.trinum = List[Int]()
        self.half = List[Vec3]()
        self.names = List[String]()
        for p in paths:
            var md = load_stl(p)
            var adr = len(self.tri) // MESH_ARENA_RECORD
            var n = len(md.indices) // 3
            var hx = Float32(0)
            var hy = Float32(0)
            var hz = Float32(0)
            for t in range(n):
                for c in range(3):
                    var v = md.vertices[Int(md.indices[t * 3 + c])]
                    self.tri.append(v.px)
                    self.tri.append(v.py)
                    self.tri.append(v.pz)
                    hx = max(hx, abs(v.px))
                    hy = max(hy, abs(v.py))
                    hz = max(hz, abs(v.pz))
            self.triadr.append(adr)
            self.trinum.append(n)
            self.half.append(Vec3(hx, hy, hz))
            self.names.append(p)

    def __init__(out self, tri: List[Scalar[DT]], name: String):
        """One mesh from its triangles, nine floats each."""
        self.tri = tri.copy()
        self.triadr = [0]
        self.trinum = [len(tri) // MESH_ARENA_RECORD]
        var hx = Float32(0)
        var hy = Float32(0)
        var hz = Float32(0)
        for i in range(len(tri) // 3):
            hx = max(hx, abs(tri[3 * i]))
            hy = max(hy, abs(tri[3 * i + 1]))
            hz = max(hz, abs(tri[3 * i + 2]))
        self.half = [Vec3(hx, hy, hz)]
        self.names = [name]


struct Arena(Movable):
    """The soup plus one tree, as `Model.mesh_tris` holds them."""

    var data: List[Scalar[DT]]
    var bvhadr: List[Int]
    var bvhnum: List[Int]

    def __init__(out self, soup: Soup, sah: Bool) raises:
        var nodes = List[Scalar[DT]]()
        self.bvhadr = List[Int]()
        self.bvhnum = List[Int]()
        build_mesh_bvh[DT](
            soup.tri, soup.triadr, soup.trinum, nodes, self.bvhadr,
            self.bvhnum, sah=sah,
        )
        self.data = soup.tri.copy()
        for i in range(len(nodes)):
            self.data.append(nodes[i])


def _paths() -> List[String]:
    var p = List[String]()
    p.append("tests/physics3d/assets/ngon100_prism.stl")
    p.append("tests/physics3d/assets/notch.stl")
    p.append("noeira/envs/robots/assets/so_arm101/moving_jaw_so101_v1.stl")
    return p^


def _same(
    a_t: Scalar[DT], a_tri: Int, a_n: Vec3, a_u: Scalar[DT], a_v: Scalar[DT],
    b_t: Scalar[DT], b_tri: Int, b_n: Vec3, b_u: Scalar[DT], b_v: Scalar[DT],
) -> Bool:
    if a_t < 0 and b_t < 0:
        return True
    return (
        a_t == b_t and a_tri == b_tri and a_n.x == b_n.x and a_n.y == b_n.y
        and a_n.z == b_n.z and a_u == b_u and a_v == b_v
    )


@no_inline
def _walk[
    L: TensorLayout
](
    view: TileTensor[DT, L, MutAnyOrigin], h: Vec3, adr: Int, n: Int,
    bvhadr: Int, bvhnum: Int, eye: Vec3, vec: Vec3, tcut: Scalar[DT],
) -> MeshHit[DT]:
    """EVERY walk of this file, through one call that is not inlined: items 1
    and 2 compare walks bit for bit, which is sound only if they are the same
    instructions."""
    return ray_mesh_bvh[DT, L](
        Vec3(0, 0, 0), Quat(1, 0, 0, 0), h, view, adr, n, bvhadr, bvhnum,
        eye, vec, tcut,
    )


# ─── the float64 sweep ───────────────────────────────────────────────────────


struct Ray64(Copyable, ImplicitlyCopyable, Movable):
    """The ray in float64 with two unit vectors spanning the plane normal to it.

    ⚠ NOT `ray_basis`: the axis `lv` is weakest along, crossed twice. An
    oracle that borrowed the library's basis would share its defects.
    """

    var lp: V64
    var lv: V64
    var b0: V64
    var b1: V64
    var vlen: Float64

    def __init__(out self, eye: Vec3, vec: Vec3):
        self.lp = V64(Float64(eye.x), Float64(eye.y), Float64(eye.z))
        self.lv = V64(Float64(vec.x), Float64(vec.y), Float64(vec.z))
        var ax = abs(self.lv.x)
        var ay = abs(self.lv.y)
        var az = abs(self.lv.z)
        var axis = V64(0, 0, 1)
        if ax <= ay and ax <= az:
            axis = V64(1, 0, 0)
        elif ay <= az:
            axis = V64(0, 1, 0)
        self.b0 = self.lv.cross(axis).normalized()
        self.b1 = self.lv.cross(self.b0).normalized()
        self.vlen = self.lv.length()


struct Tri64(Copyable, ImplicitlyCopyable, Movable):
    """One triangle against one ray, in float64."""

    var ok: Bool
    """Neither edge-on to the ray nor of zero area."""
    var t: Float64
    """Distance to the triangle's PLANE, in units of the ray's vector."""
    var sd: Float64
    """Distance, in the plane normal to the ray, from the ray to the
    triangle's outline: positive inside, negative outside."""
    var slack: Float64
    var cos: Float64
    var u: Float64
    var v: Float64
    var hmin: Float64
    """Smallest altitude of the projected triangle: a barycentric error times
    it is a length."""
    var nrm: V64
    var ncond: Float64

    def __init__(out self):
        self.ok = False
        self.t = -1.0
        self.sd = -1e30
        self.slack = 0
        self.cos = 0
        self.u = 0
        self.v = 0
        self.hmin = 0
        self.nrm = V64(0, 0, 0)
        self.ncond = 0

    def clear(self, vlen: Float64) -> Bool:
        """The ray is inside by more than the slack, and the plane is in front
        of the origin by more than the slack."""
        return self.ok and self.sd > self.slack and self.t * vlen * self.cos > self.slack

    def ttol(self, vlen: Float64) -> Float64:
        """The slack as a distance along the ray, in units of its vector."""
        return self.slack / (self.cos * vlen)


def _v64(soup: Soup, o: Int) -> V64:
    return V64(
        Float64(soup.tri[o]), Float64(soup.tri[o + 1]), Float64(soup.tri[o + 2])
    )


def _seg(ax: Float64, ay: Float64, bx: Float64, by: Float64) -> Float64:
    """Distance from the 2D origin to the segment a-b."""
    var ex = bx - ax
    var ey = by - ay
    var l2 = ex * ex + ey * ey
    var s = Float64(0)
    if l2 > 0:
        s = -(ax * ex + ay * ey) / l2
    if s < 0:
        s = 0
    if s > 1:
        s = 1
    var qx = ax + s * ex
    var qy = ay + s * ey
    return sqrt(qx * qx + qy * qy)


def _oracle(soup: Soup, tri: Int, ray: Ray64, inside_only: Bool) -> Tri64:
    """`tri` (an arena record) against `ray`. With `inside_only`, a triangle
    the ray is outside of comes back `ok = False` at once: the sweep over a
    whole mesh asks only for the clearly hit ones."""
    var r = Tri64()
    var o = tri * MESH_ARENA_RECORD
    var v0 = _v64(soup, o)
    var v1 = _v64(soup, o + 3)
    var v2 = _v64(soup, o + 6)
    var d0 = v0 - ray.lp
    var d1 = v1 - ray.lp
    var d2 = v2 - ray.lp
    var ax = ray.b0.dot(d0)
    var ay = ray.b1.dot(d0)
    var bx = ray.b0.dot(d1)
    var by = ray.b1.dot(d1)
    var cx = ray.b0.dot(d2)
    var cy = ray.b1.dot(d2)
    # Twice the projected triangle's signed area, and the origin against each
    # edge, turned so that inside is positive whatever the winding.
    var area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    var sgn = Float64(1) if area >= 0 else Float64(-1)
    var c0 = sgn * ((by - ay) * ax - (bx - ax) * ay)
    var c1 = sgn * ((cy - by) * bx - (cx - bx) * by)
    var c2 = sgn * ((ay - cy) * cx - (ax - cx) * cy)
    var inside = area != 0 and c0 >= 0 and c1 >= 0 and c2 >= 0
    if inside_only and not inside:
        return r
    var nrm = (v0 - v2).cross(v1 - v2)
    var nlen = nrm.length()
    var denom = ray.lv.dot(nrm)
    if area == 0 or denom == 0 or nlen == 0:
        return r
    r.ok = True
    var dist = _seg(ax, ay, bx, by)
    var e1 = _seg(bx, by, cx, cy)
    var e2 = _seg(cx, cy, ax, ay)
    var l0 = sqrt((bx - ax) * (bx - ax) + (by - ay) * (by - ay))
    var l1 = sqrt((cx - bx) * (cx - bx) + (cy - by) * (cy - by))
    var l2 = sqrt((ax - cx) * (ax - cx) + (ay - cy) * (ay - cy))
    r.sd = min(dist, min(e1, e2))
    if not inside:
        r.sd = -r.sd
    r.slack = K_TOL * EPS32 * max(d0.length(), max(d1.length(), d2.length()))
    r.t = -(ray.lp - v2).dot(nrm) / denom
    r.cos = abs(denom) / (ray.vlen * nlen)
    # Weights of v0 and v1, as `ray_triangle` returns them.
    r.u = c1 / abs(area)
    r.v = c2 / abs(area)
    r.hmin = abs(area) / max(l0, max(l1, l2))
    r.nrm = nrm / nlen
    r.ncond = (v0 - v2).length() * (v1 - v2).length() / nlen
    return r


struct Worst(Movable):
    """The largest error of an ADMITTED hit, in units of `EPS32 * dmax`
    (`K_TOL` of them is the limit), and the refusals by reason."""

    var edge: Float64
    var t: Float64
    var bary: Float64
    var nrm: Float64
    var refused: List[Int]

    def __init__(out self):
        self.edge = 0
        self.t = 0
        self.bary = 0
        self.nrm = 0
        self.refused = List[Int]()
        for _ in range(7):
            self.refused.append(0)

    def total(self) -> Int:
        var s = 0
        for i in range(len(self.refused)):
            s += self.refused[i]
        return s


comptime REFUSALS = "[miss with a clear hit, triangle out of the mesh, ray clearly outside its triangle, t off the plane, barycentrics off, normal off, a clear hit is nearer]"


def _admit(
    soup: Soup, adr: Int, n: Int, ray: Ray64, hit: MeshHit[DT],
    nclear: Int, near: Float64, mut w: Worst,
):
    """Item 3 for one answer. `nclear` and `near` come from the float64 sweep
    of the whole mesh: how many triangles the ray clearly hits, and the
    smallest `t + ttol` among them."""
    if hit.t < 0:
        if nclear > 0:
            w.refused[0] += 1
        return
    if hit.tri < adr or hit.tri >= adr + n:
        w.refused[1] += 1
        return
    var o = _oracle(soup, hit.tri, ray, False)
    if not o.ok or o.sd < -o.slack:
        w.refused[2] += 1
        return
    var unit = o.slack / K_TOL
    var e_t = abs(Float64(hit.t) - o.t) * ray.vlen * o.cos
    var e_b = max(abs(Float64(hit.bu) - o.u), abs(Float64(hit.bv) - o.v)) * o.hmin
    var dn = V64(
        Float64(hit.normal.x), Float64(hit.normal.y), Float64(hit.normal.z)
    ) - o.nrm
    # The normal has no length to scale by: its own error is `eps32` times
    # the conditioning of the cross product it comes from.
    var e_n = dn.length() / o.ncond * (unit / EPS32)
    if e_t > o.slack:
        w.refused[3] += 1
        return
    if e_b > o.slack:
        w.refused[4] += 1
        return
    if e_n > o.slack:
        w.refused[5] += 1
        return
    if near < o.t - o.ttol(ray.vlen):
        w.refused[6] += 1
        return
    w.edge = max(w.edge, -o.sd / unit)
    w.t = max(w.t, e_t / unit)
    w.bary = max(w.bary, e_b / unit)
    w.nrm = max(w.nrm, e_n / unit)


def test_trees_and_cut_match_the_linear_sweep() raises:
    var soup = Soup(_paths())
    var sah = Arena(soup, True)
    var med = Arena(soup, False)
    var pos = Vec3(0, 0, 0)
    var quat = Quat(1, 0, 0, 0)
    comptime NOCUT = Scalar[DT](-1)

    # The trees are well-formed (2n - 1 nodes each) and they are DIFFERENT.
    var differ = False
    for mi in range(len(soup.trinum)):
        assert_equal(sah.bvhnum[mi], 2 * soup.trinum[mi] - 1)
        assert_equal(med.bvhnum[mi], 2 * soup.trinum[mi] - 1)
    for i in range(len(sah.data)):
        if sah.data[i] != med.data[i]:
            differ = True
            break
    assert_true(differ, "the SAH and median trees are identical — the `sah`"
                        " flag does not reach the builder, so item 1 is vacuous")

    var lin_view = TileTensor(soup.tri, rl1(len(soup.tri)))
    var sah_view = TileTensor(sah.data, rl1(len(sah.data)))
    var med_view = TileTensor(med.data, rl1(len(med.data)))

    var rng = Lcg(0x5A4B1D)
    var bad_trees = 0
    var bad_cut = 0
    var w_sweep = Worst()
    var w_walk = Worst()
    var bit_equal = 0
    var hits = 0
    var ties = 0
    var clear = 0
    var ns_sah = 0
    var ns_med = 0
    var total = 0
    for mi in range(len(soup.trinum)):
        var adr = soup.triadr[mi]
        var n = soup.trinum[mi]
        var h = soup.half[mi]
        var mesh_hits = 0
        var mesh_ties = 0
        for k in range(NRAY):
            var eye: Vec3
            var vec: Vec3
            var third = k % 3
            if third == 2:
                # From INSIDE the box, a random direction.
                eye = Vec3(
                    Scalar[DT](rng.sym(Float64(h.x))),
                    Scalar[DT](rng.sym(Float64(h.y))),
                    Scalar[DT](rng.sym(Float64(h.z))),
                )
                vec = Vec3(
                    Scalar[DT](rng.sym(1.0)), Scalar[DT](rng.sym(1.0)),
                    Scalar[DT](rng.sym(1.0)),
                )
            else:
                eye = Vec3(
                    Scalar[DT](rng.sym(3.0 * Float64(h.x))),
                    Scalar[DT](rng.sym(3.0 * Float64(h.y))),
                    Scalar[DT](rng.sym(3.0 * Float64(h.z))),
                )
                var aim: Vec3
                if third == 1:
                    # EXACTLY at a vertex: every triangle sharing it is hit at
                    # the same distance — the tie rule's case.
                    var t = Int(rng.u() * Float64(n))
                    if t >= n:
                        t = n - 1
                    var o = (adr + t) * MESH_ARENA_RECORD
                    aim = Vec3(soup.tri[o], soup.tri[o + 1], soup.tri[o + 2])
                else:
                    aim = Vec3(
                        Scalar[DT](rng.sym(Float64(h.x))),
                        Scalar[DT](rng.sym(Float64(h.y))),
                        Scalar[DT](rng.sym(Float64(h.z))),
                    )
                vec = aim - eye
            total += 1

            var lin = ray_mesh[DT, DYN1](pos, quat, h, lin_view, adr, n, eye, vec)
            var t0 = perf_counter_ns()
            var s = _walk(
                sah_view, h, adr, n, sah.bvhadr[mi], sah.bvhnum[mi], eye, vec,
                NOCUT,
            )
            var t1 = perf_counter_ns()
            var m = _walk(
                med_view, h, adr, n, med.bvhadr[mi], med.bvhnum[mi], eye, vec,
                NOCUT,
            )
            var t2 = perf_counter_ns()
            ns_sah += Int(t1 - t0)
            ns_med += Int(t2 - t1)

            # Item 1: the two trees, bit for bit.
            if not _same(s.t, s.tri, s.normal, s.bu, s.bv,
                         m.t, m.tri, m.normal, m.bu, m.bv):
                bad_trees += 1

            # Item 3: the float64 sweep of the whole mesh, then each leg.
            var ray = Ray64(eye, vec)
            var nclear = 0
            var near = Float64(1e300)
            for t in range(n):
                var oc = _oracle(soup, adr + t, ray, True)
                if oc.clear(ray.vlen):
                    nclear += 1
                    near = min(near, oc.t + oc.ttol(ray.vlen))
            _admit(soup, adr, n, ray, lin, nclear, near, w_sweep)
            _admit(soup, adr, n, ray, s, nclear, near, w_walk)
            if _same(lin.t, lin.tri, lin.normal, lin.bu, lin.bv,
                     s.t, s.tri, s.normal, s.bu, s.bv):
                bit_equal += 1
            if s.t >= 0 and _oracle(soup, s.tri, ray, False).clear(ray.vlen):
                clear += 1

            if lin.t >= 0:
                mesh_hits += 1
                # Ties: how many triangles hit at EXACTLY the winning
                # distance (vertex-aimed rays only; the sweep over one-triangle
                # windows runs the same `ray_triangle`).
                if third == 1:
                    var at = 0
                    for t in range(n):
                        var one = ray_mesh[DT, DYN1](
                            pos, quat, h, lin_view, adr + t, 1, eye, vec
                        )
                        if one.t == lin.t:
                            at += 1
                    if at >= 2:
                        mesh_ties += 1

            # Item 2: the cut, against the same walk uncut — at the hit
            # (miss), just beyond (the uncut answer), half (miss).
            if s.t >= 0:
                var c_at = _walk(
                    sah_view, h, adr, n, sah.bvhadr[mi], sah.bvhnum[mi], eye,
                    vec, s.t,
                )
                var c_beyond = _walk(
                    sah_view, h, adr, n, sah.bvhadr[mi], sah.bvhnum[mi], eye,
                    vec, s.t * Scalar[DT](1.0001) + Scalar[DT](1e-12),
                )
                var c_half = _walk(
                    sah_view, h, adr, n, sah.bvhadr[mi], sah.bvhnum[mi], eye,
                    vec, s.t * Scalar[DT](0.5),
                )
                if c_at.t >= 0 or c_half.t >= 0:
                    bad_cut += 1
                if not _same(s.t, s.tri, s.normal, s.bu, s.bv,
                             c_beyond.t, c_beyond.tri, c_beyond.normal,
                             c_beyond.bu, c_beyond.bv):
                    bad_cut += 1
            else:
                var c = _walk(
                    sah_view, h, adr, n, sah.bvhadr[mi], sah.bvhnum[mi], eye,
                    vec, Scalar[DT](1e6),
                )
                if c.t >= 0:
                    bad_cut += 1
        print("  ", soup.names[mi], ":", n, "triangles,", mesh_hits, "of",
              NRAY, "rays hit,", mesh_ties, "exact ties")
        hits += mesh_hits
        ties += mesh_ties

    print("  walk time over", total, "rays: SAH", ns_sah // 1000, "us, median",
          ns_med // 1000, "us —", Float64(Int(Float64(ns_med) / Float64(ns_sah) * 100.0)) / 100.0,
          "x")
    print("  SAH against median, not bit-equal:", bad_trees, "  cut:", bad_cut)
    print("  walk bit-equal to the sweep on", bit_equal, "of", total,
          "rays;", clear, "walk answers are clear hits")
    print("  refused against the float64 sweep", REFUSALS)
    print("    sweep", w_sweep.refused, " walk", w_walk.refused)
    print("  worst admitted error, in eps32 * dmax (limit", K_TOL, "):")
    print("    sweep: edge", w_sweep.edge, " t", w_sweep.t, " bary", w_sweep.bary,
          " normal", w_sweep.nrm)
    print("    walk:  edge", w_walk.edge, " t", w_walk.t, " bary", w_walk.bary,
          " normal", w_walk.nrm)
    assert_true(hits > total // 4, "too few rays hit a mesh — the comparison is"
                                   " mostly misses and says little")
    assert_true(ties > 0, "no ray hit an exact tie — the tie rule is untested")
    assert_true(clear > total // 4, "too few rays have a clear winner — item 3"
                                    " admits almost anything on the others")
    assert_equal(bad_trees, 0, "the SAH and the median tree disagree")
    assert_equal(bad_cut, 0, "`tcut` changed an answer it may only drop")
    assert_equal(w_sweep.total(), 0, "the linear sweep returns an answer the"
                                     " float64 sweep does not admit")
    assert_equal(w_walk.total(), 0, "the BVH walk returns an answer the"
                                    " float64 sweep does not admit")


def test_an_exact_tie_goes_to_the_lower_index() raises:
    """Two triangles, A and B, stored A B A B A B: the copies of a triangle
    are hit at the same distance bit for bit, whatever the instructions, so
    each leg must return record 0 or 1.

    A second batch of rays STARTS ON the third vertex of A or of B, which is
    strictly inside the mesh's box: `ray_triangle` then returns exactly 0 for
    every copy (its right-hand side is exactly zero), the best hit is 0 and
    so is the entry distance of every node the origin is in. That is the one
    case where the node test's `tmin <= x` differs from `tmin < x` (the
    builder pads its boxes, so a tied triangle is otherwise in a box entered
    strictly earlier), and the strict test returns whichever copy the tree
    visits first.
    """
    var a = [
        Float32(-0.05), Float32(-0.05), Float32(-0.025),
        Float32(0.05), Float32(-0.05), Float32(0.0),
        Float32(0.01), Float32(0.02), Float32(0.005),
    ]
    var b = [
        Float32(-0.05), Float32(-0.05), Float32(-0.025),
        Float32(0.05), Float32(0.05), Float32(0.025),
        Float32(-0.02), Float32(0.03), Float32(0.0),
    ]
    var tri = List[Scalar[DT]]()
    for _ in range(3):
        for i in range(9):
            tri.append(a[i])
        for i in range(9):
            tri.append(b[i])
    var soup = Soup(tri, "two triangles, each three times")
    var sah = Arena(soup, True)
    var med = Arena(soup, False)
    var n = soup.trinum[0]
    var h = soup.half[0]
    assert_equal(n, 6)
    var lin_view = TileTensor(soup.tri, rl1(len(soup.tri)))
    var sah_view = TileTensor(sah.data, rl1(len(sah.data)))
    var med_view = TileTensor(med.data, rl1(len(med.data)))

    var rng = Lcg(0x71E5)
    var hits = 0
    var on_a = 0
    var on_b = 0
    var bad_sweep = 0
    var bad_sah = 0
    var bad_med = 0
    comptime NTIE = 600
    for k in range(NTIE):
        var eye = Vec3(
            Scalar[DT](rng.sym(3.0 * Float64(h.x))),
            Scalar[DT](rng.sym(3.0 * Float64(h.y))),
            Scalar[DT](rng.sym(3.0 * Float64(h.z))),
        )
        # Aimed well inside A or B: weights of at least 0.2 on each vertex.
        var o = (k % 2) * MESH_ARENA_RECORD
        var w0 = Scalar[DT](0.2 + 0.2 * rng.u())
        var w1 = Scalar[DT](0.2 + 0.2 * rng.u())
        var w2 = Scalar[DT](1) - w0 - w1
        var aim = Vec3(
            w0 * soup.tri[o] + w1 * soup.tri[o + 3] + w2 * soup.tri[o + 6],
            w0 * soup.tri[o + 1] + w1 * soup.tri[o + 4] + w2 * soup.tri[o + 7],
            w0 * soup.tri[o + 2] + w1 * soup.tri[o + 5] + w2 * soup.tri[o + 8],
        )
        var vec = aim - eye
        var lin = ray_mesh[DT, DYN1](
            Vec3(0, 0, 0), Quat(1, 0, 0, 0), h, lin_view, 0, n, eye, vec
        )
        var s = _walk(
            sah_view, h, 0, n, sah.bvhadr[0], sah.bvhnum[0], eye, vec,
            Scalar[DT](-1),
        )
        var m = _walk(
            med_view, h, 0, n, med.bvhadr[0], med.bvhnum[0], eye, vec,
            Scalar[DT](-1),
        )
        if lin.t < 0 or s.t < 0 or m.t < 0:
            continue
        hits += 1
        if lin.tri == 0:
            on_a += 1
        if lin.tri == 1:
            on_b += 1
        if lin.tri > 1:
            bad_sweep += 1
        if s.tri > 1:
            bad_sah += 1
        if m.tri > 1:
            bad_med += 1
    print("  ", hits, "of", NTIE, "rays hit all three ways (", on_a, "on A,",
          on_b, "on B ); a later copy returned: sweep", bad_sweep, " SAH",
          bad_sah, " median", bad_med)

    # From the third vertex of A (k even) or of B (k odd), any direction.
    var zero = 0
    var zbad_sweep = 0
    var zbad_sah = 0
    var zbad_med = 0
    for k in range(NTIE):
        var o = (k % 2) * MESH_ARENA_RECORD + 6
        var eye = Vec3(soup.tri[o], soup.tri[o + 1], soup.tri[o + 2])
        var vec = Vec3(
            Scalar[DT](rng.sym(1.0)), Scalar[DT](rng.sym(1.0)),
            Scalar[DT](rng.sym(1.0)),
        )
        var lin = ray_mesh[DT, DYN1](
            Vec3(0, 0, 0), Quat(1, 0, 0, 0), h, lin_view, 0, n, eye, vec
        )
        var s = _walk(
            sah_view, h, 0, n, sah.bvhadr[0], sah.bvhnum[0], eye, vec,
            Scalar[DT](-1),
        )
        var m = _walk(
            med_view, h, 0, n, med.bvhadr[0], med.bvhnum[0], eye, vec,
            Scalar[DT](-1),
        )
        if lin.t != 0 or s.t != 0 or m.t != 0:
            continue
        zero += 1
        if lin.tri > 1:
            zbad_sweep += 1
        if s.tri > 1:
            zbad_sah += 1
        if m.tri > 1:
            zbad_med += 1
    print("  ", zero, "of", NTIE, "rays from a vertex hit at exactly 0 all"
          " three ways; a later copy returned: sweep", zbad_sweep, " SAH",
          zbad_sah, " median", zbad_med)
    assert_true(zero > NTIE // 2, "too few rays from a vertex hit at exactly 0")
    assert_equal(zbad_sweep, 0, "the sweep gave a tie at 0 to a later copy")
    assert_equal(zbad_sah, 0, "the SAH walk gave a tie at 0 to a later copy")
    assert_equal(zbad_med, 0, "the median walk gave a tie at 0 to a later copy")
    assert_true(hits > NTIE // 2, "too few rays hit the two triangles")
    assert_true(on_a > NTIE // 8 and on_b > NTIE // 8,
                "one of the two triangles is hardly ever the nearest")
    assert_equal(bad_sweep, 0, "the sweep gave a tie to a later copy")
    assert_equal(bad_sah, 0, "the SAH walk gave a tie to a later copy")
    assert_equal(bad_med, 0, "the median walk gave a tie to a later copy")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
