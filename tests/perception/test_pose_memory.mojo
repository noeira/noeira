"""The pose memory: retrieval against a brute-force search, and the pose sampler.

    pixi run mojo run -I . tests/perception/test_pose_memory.mojo

* RETRIEVAL. `PoseMemory.retrieve` (a k-d tree, then two bounded selections)
  must return exactly what `brute` below returns: a linear scan and two
  repeated selections, written here and sharing no code with the module. On
  random sets of 0 to 5 000 references, on a lattice where distances and
  cosines tie exactly and references sit exactly ON the radius, and on a memory
  whose last references were added after `build`.
  ⚠ The run also counts what the queries exercised: the cut to the `p` best
  aligned must have dropped references, the answer must differ from the `k`
  nearest alone, and some queries must find fewer than `k`. Without those
  counts a set of queries that never reaches a branch would pass it.
* THE SAMPLER, in a room of footprints with a table, a post and two closed
  pockets (0.36 m² and 1 m²): the count is the density times the area times the
  band; every pose is at least `clearance` from every footprint, measured on
  the footprints themselves and not on the grid; the small pocket holds no
  pose and the large one does; poses spread as the free area does; the poses at
  one density are the first poses of a higher one. The same on a grid built
  from occupied cells, measured against the cells' squares.
"""

from std.math import cos, sin, sqrt, pi
from std.testing import assert_true, TestSuite
from std.time import perf_counter_ns

from noeira.planners.nav2d import NavGrid, Footprint
from noeira.perception import (
    RefPose,
    PoseMemory,
    PoseBand,
    navigable_cells,
    navigable_area,
    pose_count,
    sample_poses,
    lidar_uniforms,
)


# ── retrieval ────────────────────────────────────────────────────────────────


def brute(poses: List[RefPose], q: RefPose, radius: Float64, p: Int, k: Int, mut out: List[Int]) -> Int:
    """The rule by exhaustion; ties to the lower id. Returns the count in range."""
    out.clear()
    var qfx = cos(q.pitch) * cos(q.yaw)
    var qfy = cos(q.pitch) * sin(q.yaw)
    var qfz = sin(q.pitch)
    var cand = List[Int]()
    var cosv = List[Float64]()
    var d2v = List[Float64]()
    for i in range(len(poses)):
        var dx = poses[i].x - q.x
        var dy = poses[i].y - q.y
        var dz = poses[i].z - q.z
        var d2 = dx * dx + dy * dy + dz * dz
        if d2 <= radius * radius:
            cand.append(i)
            d2v.append(d2)
            var cp = cos(poses[i].pitch)
            cosv.append(cp * cos(poses[i].yaw) * qfx + cp * sin(poses[i].yaw) * qfy + sin(poses[i].pitch) * qfz)
    var n_in = len(cand)
    var taken = List[Bool](length=n_in, fill=False)
    var kept = List[Int]()
    for _ in range(min(p, n_in)):
        var best = -1
        for t in range(n_in):
            if taken[t]:
                continue
            if best < 0 or cosv[t] > cosv[best]:  # `cand` ascends, so the first maximum has the lowest id
                best = t
        taken[best] = True
        kept.append(best)
    var used = List[Bool](length=len(kept), fill=False)
    for _ in range(min(k, len(kept))):
        var best = -1
        for t in range(len(kept)):
            if used[t]:
                continue
            if best < 0:
                best = t
            elif d2v[kept[t]] < d2v[kept[best]]:
                best = t
            elif d2v[kept[t]] == d2v[kept[best]] and cand[kept[t]] < cand[kept[best]]:
                best = t
        used[best] = True
        out.append(cand[kept[best]])
    return n_in


def same_as_brute(
    mem: PoseMemory, poses: List[RefPose], q: RefPose, radius: Float64, p: Int, k: Int, what: String,
) raises -> Int:
    """Assert one query; returns the count in range."""
    var want = List[Int]()
    var n_in = brute(poses, q, radius, p, k, want)
    var got = mem.retrieve(q, radius, p, k)
    assert_true(got.in_range == n_in,
                what + ": " + String(got.in_range) + " in range, brute force " + String(n_in))
    assert_true(len(got.ids) == len(want),
                what + ": " + String(len(got.ids)) + " ids, brute force " + String(len(want)))
    for t in range(len(want)):
        assert_true(got.ids[t] == want[t],
                    what + ": rank " + String(t) + " is " + String(got.ids[t]) + ", brute force " + String(want[t]))
    return n_in


def random_poses(
    n: Int, seed: Int, x0: Float64, x1: Float64, y0: Float64, y1: Float64, z0: Float64, z1: Float64,
) -> List[RefPose]:
    var out = List[RefPose]()
    for i in range(n):
        var u = lidar_uniforms[DType.float64](UInt64(seed), i, 0, 0)
        var v = lidar_uniforms[DType.float64](UInt64(seed), i, 1, 0)
        out.append(RefPose(
            x0 + u[0] * (x1 - x0), y0 + u[1] * (y1 - y0), z0 + u[2] * (z1 - z0),
            -pi + 2.0 * pi * v[0], -0.44 + 1.14 * v[1],
        ))
    return out^


def memory_of(poses: List[RefPose]) -> PoseMemory:
    var mem = PoseMemory()
    for i in range(len(poses)):
        _ = mem.add(poses[i])
    mem.build()
    return mem^


def test_retrieval_equals_brute_force_on_random_sets() raises:
    var sizes = [0, 1, 3, 17, 400, 5000]
    var radii = [1.5, 0.5, 1.5, 10.0, 1.5]
    var ps = [64, 8, 4, 64, 0]
    var ks = [4, 4, 8, 4, 4]
    var p_cut = 0      # queries whose range held more than p references
    var short = 0      # queries that found fewer than k
    var not_nearest = 0  # queries whose answer is not the k nearest in range
    var asked = 0
    for si in range(len(sizes)):
        var poses = random_poses(sizes[si], 11 + si, -3.0, 3.0, -2.0, 2.0, 1.1, 1.4)
        var mem = memory_of(poses)
        assert_true(len(mem) == sizes[si] and mem.indexed == sizes[si], "the memory's size")
        # 250 priors in the box, 50 up to 2.5 m outside it
        var qin = random_poses(250, 100 + si, -3.0, 3.0, -2.0, 2.0, 1.1, 1.4)
        var qout = random_poses(50, 200 + si, -5.5, 5.5, -4.5, 4.5, 0.6, 1.9)
        for qi in range(300):
            var q = qin[qi] if qi < 250 else qout[qi - 250]
            for c in range(len(radii)):
                var n_in = same_as_brute(mem, poses, q, radii[c], ps[c], ks[c],
                                         "n " + String(sizes[si]) + ", query " + String(qi) + ", config " + String(c))
                asked += 1
                if c == 0:
                    if n_in > ps[c]:
                        p_cut += 1
                    if n_in < ks[c]:
                        short += 1
                    var nearest = List[Int]()
                    _ = brute(poses, q, radii[c], len(poses) + 1, ks[c], nearest)
                    var got = mem.retrieve(q, radii[c], ps[c], ks[c])
                    var differs = len(nearest) != len(got.ids)
                    for t in range(min(len(nearest), len(got.ids))):
                        if nearest[t] != got.ids[t]:
                            differs = True
                    if differs:
                        not_nearest += 1
    print("  random sets:", asked, "queries equal to brute force;", p_cut, "cut to the p best aligned,",
          not_nearest, "differ from the k nearest,", short, "found fewer than k")
    assert_true(p_cut > 200, "the cut to the p best aligned was hardly exercised")
    assert_true(not_nearest > 200, "the viewing direction hardly changed an answer")
    assert_true(short > 100, "hardly any query found fewer than k")


def test_retrieval_on_a_lattice_with_exact_ties() raises:
    # Positions on a 0.25 m lattice, four headings at each, and a repeat of every fifth reference:
    # every distance is exact in binary, so equal distances and equal cosines are EQUAL, and the lower id
    # must win. The radius 0.75 m is three lattice steps: references sit exactly on it.
    var poses = List[RefPose]()
    for a in range(12):
        for b in range(8):
            for c in range(2):
                for h in range(4):
                    poses.append(RefPose(0.25 * Float64(a), 0.25 * Float64(b), 0.25 * Float64(c),
                                         0.5 * pi * Float64(h), 0.0))
    var n0 = len(poses)
    for i in range(0, n0, 5):
        poses.append(poses[i])
    var mem = memory_of(poses)
    var on_radius = 0
    var yaws = [0.0, 0.5 * pi, 0.3]
    var asked = 0
    for a in range(-2, 26):
        for b in range(-2, 18):
            var q = RefPose(0.125 * Float64(a), 0.125 * Float64(b), 0.25 * Float64((a + b + 4) % 2), yaws[(a + 2 * b + 6) % 3], 0.0)
            for i in range(len(poses)):
                var dx = poses[i].x - q.x
                var dy = poses[i].y - q.y
                var dz = poses[i].z - q.z
                if dx * dx + dy * dy + dz * dz == 0.5625:
                    on_radius += 1
            _ = same_as_brute(mem, poses, q, 0.75, 64, 4, "lattice (" + String(a) + ", " + String(b) + ")")
            _ = same_as_brute(mem, poses, q, 0.75, 5, 8, "lattice, p under k (" + String(a) + ", " + String(b) + ")")
            _ = same_as_brute(mem, poses, q, 0.25, 64, 4, "lattice, one step (" + String(a) + ", " + String(b) + ")")
            asked += 3
    print("  lattice:", asked, "queries equal to brute force;", on_radius, "references exactly on the radius")
    assert_true(on_radius > 1000, "no reference sat on the radius: the inclusive bound was not tested")


def test_references_added_after_build_are_found() raises:
    var poses = random_poses(3000, 31, -3.0, 3.0, -2.0, 2.0, 1.1, 1.4)
    var mem = PoseMemory()
    for i in range(1800):
        _ = mem.add(poses[i])
    mem.build()
    for i in range(1800, 3000):
        var id = mem.add(poses[i])
        assert_true(id == i, "add returns the reference's id")
    assert_true(mem.indexed == 1800 and len(mem) == 3000, "1800 indexed, 1200 added since")
    var qs = random_poses(200, 32, -3.0, 3.0, -2.0, 2.0, 1.1, 1.4)
    var late = 0
    for qi in range(200):
        _ = same_as_brute(mem, poses, qs[qi], 1.5, 64, 4, "stale index, query " + String(qi))
        var got = mem.retrieve(qs[qi])
        for t in range(len(got.ids)):
            if got.ids[t] >= 1800:
                late += 1
    assert_true(late > 100, "hardly any answer came from the references added after build")
    mem.build()
    assert_true(mem.indexed == 3000, "a second build indexes everything")
    for qi in range(200):
        _ = same_as_brute(mem, poses, qs[qi], 1.5, 64, 4, "rebuilt index, query " + String(qi))
    var p0 = mem.pose(2999)
    assert_true(p0.x == poses[2999].x and p0.yaw == poses[2999].yaw and p0.pitch == poses[2999].pitch,
                "pose(id) returns what was added")
    print("  after build:", late, "of 800 retrieved ids were references added after the index was built")


# ── the sampler ──────────────────────────────────────────────────────────────

comptime X0 = -3.0
comptime Y0 = -2.0
comptime X1 = 3.0
comptime Y1 = 2.0
comptime RES = 0.05
comptime CLEARANCE = 0.05


def room() -> List[Footprint]:
    var fps = List[Footprint]()
    # four walls just inside the box
    fps.append(Footprint.rect(0.0, 1.95, 3.0, 0.05, 0.0))
    fps.append(Footprint.rect(0.0, -1.95, 3.0, 0.05, 0.0))
    fps.append(Footprint.rect(-2.95, 0.0, 0.05, 2.0, 0.0))
    fps.append(Footprint.rect(2.95, 0.0, 0.05, 2.0, 0.0))
    # a table turned 0.5 rad, a post
    fps.append(Footprint.rect(0.8, 0.3, 0.6, 0.35, 0.5))
    fps.append(Footprint.circle(-1.5, -0.8, 0.15))
    # a closed pocket of 0.6 x 0.6 m (0.36 m²) about (-2.0, 1.0)
    fps.append(Footprint.rect(-2.0, 1.35, 0.4, 0.05, 0.0))
    fps.append(Footprint.rect(-2.0, 0.65, 0.4, 0.05, 0.0))
    fps.append(Footprint.rect(-2.35, 1.0, 0.05, 0.4, 0.0))
    fps.append(Footprint.rect(-1.65, 1.0, 0.05, 0.4, 0.0))
    # a closed pocket of 1.0 x 1.0 m about (2.0, -1.0)
    fps.append(Footprint.rect(2.0, -0.45, 0.6, 0.05, 0.0))
    fps.append(Footprint.rect(2.0, -1.55, 0.6, 0.05, 0.0))
    fps.append(Footprint.rect(1.45, -1.0, 0.05, 0.6, 0.0))
    fps.append(Footprint.rect(2.55, -1.0, 0.05, 0.6, 0.0))
    return fps^


def in_small_pocket(x: Float64, y: Float64) -> Bool:
    return x > -2.3 and x < -1.7 and y > 0.7 and y < 1.3


def in_large_pocket(x: Float64, y: Float64) -> Bool:
    return x > 1.5 and x < 2.5 and y > -1.5 and y < -0.5


def band() -> PoseBand:
    return PoseBand(1.15, 1.25, -pi, pi, -0.44, 0.70)


def test_navigable_cells_drop_small_islands() raises:
    var fps = room()
    var grid = NavGrid(fps, X0, Y0, X1, Y1, RES, 0.0)
    var mask = navigable_cells(grid, CLEARANCE)
    var small_clear = 0
    var small_kept = 0
    var large_kept = 0
    var under = 0
    var half_diag = 0.5 * RES * sqrt(2.0)
    for j in range(grid.ny):
        for i in range(grid.nx):
            var c = j * grid.nx + i
            var x = X0 + (Float64(i) + 0.5) * RES
            var y = Y0 + (Float64(j) + 0.5) * RES
            if in_small_pocket(x, y):
                if grid.clear[c] - half_diag >= CLEARANCE:
                    small_clear += 1
                if mask[c]:
                    small_kept += 1
            if in_large_pocket(x, y) and mask[c]:
                large_kept += 1
            if mask[c] and grid.clear[c] - half_diag < CLEARANCE:
                under += 1
    print("  mask:", navigable_area(grid, mask), "m2 navigable; small pocket", small_clear,
          "clear cells, kept", small_kept, "; large pocket kept", large_kept)
    assert_true(small_clear > 20, "the small pocket has no clear cell: nothing to drop")
    assert_true(small_kept == 0, "cells of an island under 0.5 m2 were kept")
    assert_true(large_kept > 200, "the pocket over 0.5 m2 was dropped")
    assert_true(under == 0, "a kept cell is under the clearance")
    # with no island limit the small pocket comes back
    var every = navigable_cells(grid, CLEARANCE, 0.0)
    var back = 0
    for c in range(len(every)):
        if every[c] and not mask[c]:
            back += 1
    assert_true(back == small_clear, "min_island 0 keeps every clear cell")


def test_sampled_poses_count_clearance_and_spread() raises:
    var fps = room()
    var grid = NavGrid(fps, X0, Y0, X1, Y1, RES, 0.0)
    var mask = navigable_cells(grid, CLEARANCE)
    var area = navigable_area(grid, mask)
    var b = band()
    var density = 4000.0
    var poses = sample_poses(grid, mask, b, density, 7)
    var n = len(poses)
    var want = Int(density * area * 0.1 + 0.5)
    print("  sampler:", n, "poses for", density, "/m3 x", area, "m2 x 0.1 m")
    assert_true(n == want and n == pose_count(density, area, b),
                "count " + String(n) + ", density x area x band " + String(want))
    assert_true(n > 5000, "too few poses for the spread checks")

    var n_cells = 0
    for c in range(len(mask)):
        if mask[c]:
            n_cells += 1
    var strip = List[Int](length=6, fill=0)
    var strip_cells = List[Int](length=6, fill=0)
    for c in range(len(mask)):
        if mask[c]:
            strip_cells[(c % grid.nx) // 20] += 1
    var zq = List[Int](length=4, fill=0)
    var yq = List[Int](length=4, fill=0)
    var pq = List[Int](length=4, fill=0)
    var left_half = 0
    var min_dist = 1.0e9
    var in_small = 0
    var in_large = 0
    for s in range(n):
        var p = poses[s]
        assert_true(p.z >= b.z_lo and p.z <= b.z_hi, "a pose outside the height band")
        assert_true(p.yaw >= b.yaw_lo and p.yaw <= b.yaw_hi, "a pose outside the yaw range")
        assert_true(p.pitch >= b.pitch_lo and p.pitch <= b.pitch_hi, "a pose outside the pitch range")
        var ij = grid.cell_of(p.x, p.y)
        assert_true(grid.in_grid(ij[0], ij[1]) and mask[ij[1] * grid.nx + ij[0]], "a pose outside the mask")
        for f in range(len(fps)):
            var d = fps[f].distance(p.x, p.y)
            if d < min_dist:
                min_dist = d
        if in_small_pocket(p.x, p.y):
            in_small += 1
        if in_large_pocket(p.x, p.y):
            in_large += 1
        strip[ij[0] // 20] += 1
        zq[min(3, Int((p.z - b.z_lo) / (b.z_hi - b.z_lo) * 4.0))] += 1
        yq[min(3, Int((p.yaw - b.yaw_lo) / (b.yaw_hi - b.yaw_lo) * 4.0))] += 1
        pq[min(3, Int((p.pitch - b.pitch_lo) / (b.pitch_hi - b.pitch_lo) * 4.0))] += 1
        var fx = (p.x - X0) / RES
        if fx - Float64(Int(fx)) < 0.5:
            left_half += 1
    print("    nearest pose to a footprint:", min_dist, "m (clearance", CLEARANCE, "); small pocket", in_small,
          "poses, large pocket", in_large)
    assert_true(min_dist >= CLEARANCE, "a pose is " + String(min_dist) + " m from a footprint")
    # ... and the bound is one the poses come near: a mask twice as cautious would pass the line above too
    assert_true(min_dist < CLEARANCE + 0.02, "no pose came within 2 cm of the clearance: the bound was not reached")
    assert_true(in_small == 0, "poses in the island under 0.5 m2")
    assert_true(in_large > 100, "no pose in the pocket over 0.5 m2")

    # Spread: each count against its share, within 4.5 standard deviations of a binomial draw.
    for k in range(6):
        var share = Float64(strip_cells[k]) / Float64(n_cells)
        var expect = Float64(n) * share
        var sd = sqrt(expect * (1.0 - share))
        assert_true(Float64(strip[k]) > expect - 4.5 * sd and Float64(strip[k]) < expect + 4.5 * sd,
                    "strip " + String(k) + ": " + String(strip[k]) + " poses, its share of the area gives " + String(expect))
    var q_exp = Float64(n) * 0.25
    var q_sd = sqrt(q_exp * 0.75)
    for k in range(4):
        assert_true(Float64(zq[k]) > q_exp - 4.5 * q_sd and Float64(zq[k]) < q_exp + 4.5 * q_sd, "heights are not even")
        assert_true(Float64(yq[k]) > q_exp - 4.5 * q_sd and Float64(yq[k]) < q_exp + 4.5 * q_sd, "yaws are not even")
        assert_true(Float64(pq[k]) > q_exp - 4.5 * q_sd and Float64(pq[k]) < q_exp + 4.5 * q_sd, "pitches are not even")
    var h_sd = sqrt(Float64(n) * 0.25)
    assert_true(Float64(left_half) > 0.5 * Float64(n) - 4.5 * h_sd and Float64(left_half) < 0.5 * Float64(n) + 4.5 * h_sd,
                "poses are not even inside their cells")
    print("    strips", strip[0], strip[1], strip[2], strip[3], strip[4], strip[5], "| heights", zq[0], zq[1], zq[2], zq[3],
          "| yaws", yq[0], yq[1], yq[2], yq[3], "| pitches", pq[0], pq[1], pq[2], pq[3])

    # Nested densities, the seed, and the errors.
    var fewer = sample_poses(grid, mask, b, 1000.0, 7)
    assert_true(len(fewer) == pose_count(1000.0, area, b) and len(fewer) < n, "the count at 1000 /m3")
    for s in range(len(fewer)):
        assert_true(fewer[s].x == poses[s].x and fewer[s].y == poses[s].y and fewer[s].z == poses[s].z
                    and fewer[s].yaw == poses[s].yaw and fewer[s].pitch == poses[s].pitch,
                    "the poses at 1000 /m3 are not the first poses at 4000 /m3")
    var other = sample_poses(grid, mask, b, 1000.0, 8)
    var same = 0
    for s in range(len(other)):
        if other[s].x == fewer[s].x:
            same += 1
    assert_true(same < 5, "another seed drew the same poses")
    assert_true(len(sample_poses(grid, mask, b, 0.0, 7)) == 0, "density 0 draws nothing")
    var raised = 0
    try:
        _ = sample_poses(grid, mask, PoseBand(1.2, 1.2, -pi, pi, 0.0, 0.0), 1000.0, 7)
    except e:
        raised += 1
    try:
        var short = List[Bool](length=10, fill=True)
        _ = sample_poses(grid, short, b, 1000.0, 7)
    except e:
        raised += 1
    assert_true(raised == 2, "an empty band or a mask of the wrong size must raise")


def test_sampled_poses_clear_the_cells_of_a_sensed_map() raises:
    # The same room as OCCUPIED CELLS (a cell is occupied when its centre is in a footprint), which is what
    # a map built from scans gives `NavGrid.set_obstacle_cells`.
    var fps = room()
    var truth = NavGrid(fps, X0, Y0, X1, Y1, RES, 0.0)
    var occ = List[Bool](length=truth.nx * truth.ny, fill=False)
    var ox = List[Float64]()
    var oy = List[Float64]()
    for j in range(truth.ny):
        for i in range(truth.nx):
            if truth.clear[j * truth.nx + i] == 0.0:
                occ[j * truth.nx + i] = True
                ox.append(X0 + (Float64(i) + 0.5) * RES)
                oy.append(Y0 + (Float64(j) + 0.5) * RES)
    var none = List[Footprint]()
    var grid = NavGrid(none, X0, Y0, X1, Y1, RES, 0.0)
    grid.set_obstacle_cells(occ)
    # Two clearances. At 0.05 m the cells' lattice alone keeps poses 0.05 m away (the nearest kept cell is a
    # whole cell off the obstacle's), so a mask that forgot the pose's place in its own cell would pass. At
    # 0.06 m it keeps that same ring of cells, 0.05 m off, and fails.
    var clearances = [CLEARANCE, 0.06]
    for ci in range(2):
        var clearance = clearances[ci]
        var mask = navigable_cells(grid, clearance)
        var poses = sample_poses(grid, mask, band(), 4000.0, 7)
        var min_dist = 1.0e9
        for s in range(len(poses)):
            for o in range(len(ox)):
                # distance from the pose to the occupied cell's SQUARE
                var dx = max(0.0, abs(poses[s].x - ox[o]) - 0.5 * RES)
                var dy = max(0.0, abs(poses[s].y - oy[o]) - 0.5 * RES)
                var d = sqrt(dx * dx + dy * dy)
                if d < min_dist:
                    min_dist = d
            assert_true(not in_small_pocket(poses[s].x, poses[s].y), "a pose in the island under 0.5 m2")
        print("  sensed cells, clearance", clearance, ":", len(poses), "poses over", navigable_area(grid, mask), "m2,",
              len(ox), "occupied cells; nearest pose to an occupied cell:", min_dist, "m")
        assert_true(len(poses) > 5000, "too few poses")
        assert_true(min_dist >= clearance, "a pose is " + String(min_dist) + " m from an occupied cell")
        assert_true(min_dist < clearance + 0.05, "no pose came near the clearance: the bound was not reached")


# ── the two together, and what a query costs ─────────────────────────────────


def test_a_sampled_memory_at_the_papers_density() raises:
    var fps = room()
    var grid = NavGrid(fps, X0, Y0, X1, Y1, RES, 0.0)
    var mask = navigable_cells(grid, CLEARANCE)
    # 1000 /m3 over a 1 m band: the paper's densest setting, about 18 000 references in this room
    var tall = PoseBand(0.7, 1.7, -pi, pi, -0.44, 0.70)
    var poses = sample_poses(grid, mask, tall, 1000.0, 3)
    var t0 = perf_counter_ns()
    var mem = memory_of(poses)
    var build_ms = Float64(perf_counter_ns() - t0) / 1.0e6
    var qs = sample_poses(grid, mask, tall, 20.0, 4)
    var in_range = 0
    for qi in range(len(qs)):
        in_range += same_as_brute(mem, poses, qs[qi], 1.5, 64, 4, "sampled memory, query " + String(qi))
    var sink = 0
    t0 = perf_counter_ns()
    for _ in range(5):
        for qi in range(len(qs)):
            var got = mem.retrieve(qs[qi])
            sink += len(got.ids)
    var us = Float64(perf_counter_ns() - t0) / 1.0e3 / Float64(5 * len(qs))
    print("  sampled memory:", len(poses), "references, built in", build_ms, "ms;", len(qs),
          "queries equal to brute force, mean", in_range // len(qs), "in range;", us, "us a query")
    assert_true(len(poses) > 15000 and len(qs) > 200, "the room gave fewer references or queries than expected")
    assert_true(sink == 5 * 4 * len(qs), "a query inside the room returned fewer than k references")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
