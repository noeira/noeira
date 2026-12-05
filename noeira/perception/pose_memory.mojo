"""A memory of posed references, retrieved by POSE, and the poses to fill it with.

    var mem = PoseMemory()
    var id = mem.add(RefPose(x, y, z, yaw, pitch))      # the caller keeps what `id` stands for
    mem.build()                                         # index what was added so far
    var got = mem.retrieve(RefPose(x, y, z, yaw, pitch))  # radius 1.5 m, 64 best aligned, 4 nearest
    got.ids                                             # nearest first
    got.in_range                                        # how many references the radius held

    var mask = navigable_cells(grid, clearance=0.05)    # where a camera may stand
    var poses = sample_poses(grid, mask, PoseBand(1.15, 1.25, -pi, pi, -0.44, 0.70), density=1000.0, seed=1)

A reference is anything recorded or rendered at a known camera pose: an image
with its keypoints for relocalisation, a keyframe that names a goal, a place. This
module holds only the POSES and answers "which references should this view be
compared with"; what a reference carries stays with the caller, indexed by the
id `add` returns.

THE RULE is the one of MERLoc (arXiv 2611.34932): of the
references within `radius` of the prior position, keep the `p` whose viewing
direction is best aligned with the prior's (cosine of the two forward axes), then
the `k` nearest of those. Position first, because a reference two rooms away is
useless however it is turned; direction second, because two cameras at one spot
looking opposite ways share no pixel; distance last, among views that already
overlap.

⚠ WHY BY POSE AND NOT BY APPEARANCE. A descriptor search returns what LOOKS
like the view, and two places can look alike (two doors, two shelves). A pose
gate cannot return the other door. It needs a prior, so it does not start a
session or recover a lost robot: `in_range < k` is the caller's signal to fall
back on an appearance search (the paper also does after five failed queries).

⚠ TIES GO TO THE LOWER ID, at both stages, so the answer does not depend on the
order the index visits its nodes in. The gate compares against a brute-force
search written apart from this file and needs the two to agree exactly.

⚠ THE INDEX IS A K-D TREE OVER WHAT `build` SAW. References added afterwards
are scanned linearly until the next `build`, so `retrieve` is always exact, and
a memory that grows by a keyframe now and then does not rebuild at each one.

THE SAMPLER draws camera poses uniformly over the free cells of a
`nav2d.NavGrid`, in a height band and a range of yaw and pitch, `density` poses
per cubic metre (the paper's default is 1000, and it finds pose retrieval ahead
of an appearance search only from 100 upwards).

⚠ A POSE IS AT LEAST `clearance` FROM AN OBSTACLE, NOT ITS CELL'S CENTRE. A cell
is kept when its centre's clearance, less half a cell diagonal, reaches
`clearance`: the distance to obstacles changes by at most the distance moved, so
every point of a kept cell clears. It costs a strip of 3.5 cm along the walls at
5 cm cells.

⚠ UNKNOWN CELLS ARE THE CALLER'S. A map built from scans has cells no scan
reached; they are not occupied, so they would be sampled. Pass
`occupied or not known` to `NavGrid.set_obstacle_cells`, and build the occupancy
over the height the robot's body sweeps (the paper takes 1.8 m of headroom).

⚠ THE DRAWS ARE COUNTER-BASED: pose n is a hash of (seed, n). The poses at a
density are therefore the first poses of any higher density on the same mask, and
a sweep over densities compares nested memories.
"""

from std.math import cos, sin

from noeira.planners.nav2d import NavGrid
from .lidar import lidar_uniforms


comptime KD_LEAF: Int = 8
"""A k-d node of this many references or fewer is scanned, not split."""


@fieldwise_init
struct RefPose(Copyable, ImplicitlyCopyable, Movable, Writable):
    """A camera pose as retrieval sees it: where it is and which way it looks.

    World frame, z up. `yaw` turns about z from the x axis; `pitch` is positive
    looking UP. Roll does not change what is in view, so it is not kept here.
    """

    var x: Float64
    var y: Float64
    var z: Float64
    var yaw: Float64
    var pitch: Float64

    def forward(self) -> Tuple[Float64, Float64, Float64]:
        """The unit viewing direction."""
        var cp = cos(self.pitch)
        return (cp * cos(self.yaw), cp * sin(self.yaw), sin(self.pitch))


struct Retrieval(Movable):
    """What `PoseMemory.retrieve` returns."""

    var ids: List[Int]
    """At most `k` reference ids, nearest first."""
    var in_range: Int
    """References within the radius, before the two cuts. Under `k`, the pose
    prior found too little: the caller's signal to search by appearance."""

    def __init__(out self, var ids: List[Int], in_range: Int):
        self.ids = ids^
        self.in_range = in_range


def _keep_smallest(mut keys: List[Float64], mut ids: List[Int], cap: Int, key: Float64, id: Int):
    """Insert (key, id) into a list kept ascending by (key, id), holding at most
    `cap` entries: the `cap` smallest seen so far."""
    var n = len(keys)
    if n == cap:
        if key > keys[n - 1] or (key == keys[n - 1] and id > ids[n - 1]):
            return
        _ = keys.pop()
        _ = ids.pop()
        n -= 1
    keys.append(key)
    ids.append(id)
    var t = n
    while t > 0 and (keys[t - 1] > key or (keys[t - 1] == key and ids[t - 1] > id)):
        keys[t] = keys[t - 1]
        ids[t] = ids[t - 1]
        t -= 1
    keys[t] = key
    ids[t] = id


struct PoseMemory(Movable, Sized):
    """Posed references and a k-d tree over their positions."""

    var px: List[Float64]
    var py: List[Float64]
    var pz: List[Float64]
    var yaw: List[Float64]
    var pitch: List[Float64]
    var fx: List[Float64]
    var fy: List[Float64]
    var fz: List[Float64]
    var perm: List[Int]
    """The indexed ids in tree order: the node of `perm[lo:hi]` is the entry at
    `(lo + hi) // 2`, its two subtrees the entries before and after it."""
    var axis: List[Int]
    """The axis each node splits on, at the node's place in `perm`."""
    var indexed: Int
    """References the tree holds; ids from here on are scanned."""

    def __init__(out self):
        self.px = List[Float64]()
        self.py = List[Float64]()
        self.pz = List[Float64]()
        self.yaw = List[Float64]()
        self.pitch = List[Float64]()
        self.fx = List[Float64]()
        self.fy = List[Float64]()
        self.fz = List[Float64]()
        self.perm = List[Int]()
        self.axis = List[Int]()
        self.indexed = 0

    def __len__(self) -> Int:
        return len(self.px)

    def add(mut self, pose: RefPose) -> Int:
        """Append a reference; returns its id (0, 1, 2, ... in order)."""
        var f = pose.forward()
        self.px.append(pose.x)
        self.py.append(pose.y)
        self.pz.append(pose.z)
        self.yaw.append(pose.yaw)
        self.pitch.append(pose.pitch)
        self.fx.append(f[0])
        self.fy.append(f[1])
        self.fz.append(f[2])
        return len(self.px) - 1

    def pose(self, id: Int) -> RefPose:
        return RefPose(self.px[id], self.py[id], self.pz[id], self.yaw[id], self.pitch[id])

    def _coord(self, id: Int, ax: Int) -> Float64:
        if ax == 0:
            return self.px[id]
        if ax == 1:
            return self.py[id]
        return self.pz[id]

    def _select(mut self, lo: Int, hi: Int, k: Int, ax: Int):
        """Reorder `perm[lo:hi]` so that the entry at `k` is the one a sort along
        `ax` would put there, with nothing larger before it and nothing smaller
        after. Three-way partition: a memory sampled on a lattice has thousands
        of equal coordinates, which a two-way partition handles in O(n²)."""
        var a = lo
        var b = hi
        while b - a > 1:
            var c0 = self._coord(self.perm[a], ax)
            var c1 = self._coord(self.perm[(a + b) // 2], ax)
            var c2 = self._coord(self.perm[b - 1], ax)
            # the median of three as the pivot
            var pv: Float64
            if (c0 <= c1 and c1 <= c2) or (c2 <= c1 and c1 <= c0):
                pv = c1
            elif (c1 <= c0 and c0 <= c2) or (c2 <= c0 and c0 <= c1):
                pv = c0
            else:
                pv = c2
            var lt = a
            var i = a
            var gt = b
            while i < gt:
                var c = self._coord(self.perm[i], ax)
                if c < pv:
                    var t = self.perm[lt]
                    self.perm[lt] = self.perm[i]
                    self.perm[i] = t
                    lt += 1
                    i += 1
                elif c > pv:
                    gt -= 1
                    var t = self.perm[gt]
                    self.perm[gt] = self.perm[i]
                    self.perm[i] = t
                else:
                    i += 1
            if k < lt:
                b = lt
            elif k >= gt:
                a = gt
            else:
                return

    def build(mut self):
        """Index every reference added so far (again, from scratch)."""
        var n = len(self.px)
        self.perm = List[Int](length=n, fill=0)
        self.axis = List[Int](length=n, fill=0)
        for i in range(n):
            self.perm[i] = i
        var stack = List[Int]()
        stack.append(0)
        stack.append(n)
        while len(stack) > 0:
            var hi = stack.pop()
            var lo = stack.pop()
            if hi - lo <= KD_LEAF:
                continue
            # split the axis the node spreads most along
            var best_ax = 0
            var best_spread = -1.0
            for ax in range(3):
                var mn = self._coord(self.perm[lo], ax)
                var mx = mn
                for t in range(lo + 1, hi):
                    var c = self._coord(self.perm[t], ax)
                    if c < mn:
                        mn = c
                    if c > mx:
                        mx = c
                if mx - mn > best_spread:
                    best_spread = mx - mn
                    best_ax = ax
            var mid = (lo + hi) // 2
            self._select(lo, hi, mid, best_ax)
            self.axis[mid] = best_ax
            stack.append(lo)
            stack.append(mid)
            stack.append(mid + 1)
            stack.append(hi)
        self.indexed = n

    def _d2(self, id: Int, x: Float64, y: Float64, z: Float64) -> Float64:
        var dx = self.px[id] - x
        var dy = self.py[id] - y
        var dz = self.pz[id] - z
        return dx * dx + dy * dy + dz * dz

    def in_radius(self, x: Float64, y: Float64, z: Float64, radius: Float64) -> List[Int]:
        """Ids of the references at most `radius` from (x, y, z), in no order."""
        var out = List[Int]()
        if radius < 0.0:
            return out^
        var r2 = radius * radius
        var stack = List[Int]()
        stack.append(0)
        stack.append(self.indexed)
        while len(stack) > 0:
            var hi = stack.pop()
            var lo = stack.pop()
            if hi - lo <= KD_LEAF:
                for t in range(lo, hi):
                    if self._d2(self.perm[t], x, y, z) <= r2:
                        out.append(self.perm[t])
                continue
            var mid = (lo + hi) // 2
            var id = self.perm[mid]
            if self._d2(id, x, y, z) <= r2:
                out.append(id)
            var ax = self.axis[mid]
            var q = x
            if ax == 1:
                q = y
            elif ax == 2:
                q = z
            # Entries before `mid` are at or below the node along `ax`, entries
            # after it at or above. A side is skipped on the SQUARED gap, the
            # form the test above uses, so no reference on the radius is lost
            # to a rounding that the two forms would not share.
            var diff = q - self._coord(id, ax)
            if diff <= 0.0 or diff * diff <= r2:
                stack.append(lo)
                stack.append(mid)
            if diff >= 0.0 or diff * diff <= r2:
                stack.append(mid + 1)
                stack.append(hi)
        for id in range(self.indexed, len(self.px)):
            if self._d2(id, x, y, z) <= r2:
                out.append(id)
        return out^

    def retrieve(self, prior: RefPose, radius: Float64 = 1.5, p: Int = 64, k: Int = 4) -> Retrieval:
        """The references to compare a view taken near `prior` with: within
        `radius`, the `p` best aligned in viewing direction, then the `k` nearest
        of those, nearest first. Defaults are the paper's for its classical
        backend (it takes k = 8 for the learned ones)."""
        var cand = self.in_radius(prior.x, prior.y, prior.z, radius)
        var n_in = len(cand)
        var ids = List[Int]()
        if p <= 0 or k <= 0 or n_in == 0:
            return Retrieval(ids^, n_in)
        var f = prior.forward()
        # the p best aligned: smallest of minus the cosine
        var a_key = List[Float64]()
        var a_id = List[Int]()
        for t in range(n_in):
            var id = cand[t]
            var c = self.fx[id] * f[0] + self.fy[id] * f[1] + self.fz[id] * f[2]
            _keep_smallest(a_key, a_id, p, -c, id)
        # the k nearest of those
        var d_key = List[Float64]()
        for t in range(len(a_id)):
            _keep_smallest(d_key, ids, k, self._d2(a_id[t], prior.x, prior.y, prior.z), a_id[t])
        return Retrieval(ids^, n_in)


# ── the poses to fill a memory with ──────────────────────────────────────────


@fieldwise_init
struct PoseBand(Copyable, ImplicitlyCopyable, Movable, Writable):
    """Where a camera can be on its mount: a height band and the range of its
    yaw and pitch (rad, pitch positive looking up)."""

    var z_lo: Float64
    var z_hi: Float64
    var yaw_lo: Float64
    var yaw_hi: Float64
    var pitch_lo: Float64
    var pitch_hi: Float64


def navigable_cells(grid: NavGrid, clearance: Float64, min_island: Float64 = 0.5) -> List[Bool]:
    """`[ny * nx]` (row j, column i): the cells a camera pose may be drawn in.

    A cell is kept when every point of it is at least `clearance` (m) from an
    obstacle, and when the connected free region it belongs to covers at least
    `min_island` (m²): a pocket of free cells inside a shelf or between two
    chair legs is no place the robot stands in. Regions are 4-connected, which
    is what `NavGrid`'s paths are (it does not cut corners).
    """
    var nx = grid.nx
    var ny = grid.ny
    var n = nx * ny
    var half_diag = 0.5 * grid.res * 1.4142135623730951
    var free = List[Bool](length=n, fill=False)
    for c in range(n):
        free[c] = grid.clear[c] - half_diag >= clearance
    var seen = List[Bool](length=n, fill=False)
    var cell_area = grid.res * grid.res
    for c0 in range(n):
        if not free[c0] or seen[c0]:
            continue
        var comp = List[Int]()
        comp.append(c0)
        seen[c0] = True
        var head = 0
        while head < len(comp):
            var c = comp[head]
            head += 1
            var i = c % nx
            var j = c // nx
            if i > 0 and free[c - 1] and not seen[c - 1]:
                seen[c - 1] = True
                comp.append(c - 1)
            if i < nx - 1 and free[c + 1] and not seen[c + 1]:
                seen[c + 1] = True
                comp.append(c + 1)
            if j > 0 and free[c - nx] and not seen[c - nx]:
                seen[c - nx] = True
                comp.append(c - nx)
            if j < ny - 1 and free[c + nx] and not seen[c + nx]:
                seen[c + nx] = True
                comp.append(c + nx)
        if Float64(len(comp)) * cell_area < min_island:
            for t in range(len(comp)):
                free[comp[t]] = False
    return free^


def navigable_area(grid: NavGrid, mask: List[Bool]) -> Float64:
    """The area (m²) of the cells set in `mask`."""
    var n = 0
    for c in range(len(mask)):
        if mask[c]:
            n += 1
    return Float64(n) * grid.res * grid.res


def pose_count(density: Float64, area: Float64, band: PoseBand) -> Int:
    """Poses for `density` per cubic metre over `area` and the band's height,
    rounded to the nearest."""
    return Int(density * area * (band.z_hi - band.z_lo) + 0.5)


def sample_poses(
    grid: NavGrid, mask: List[Bool], band: PoseBand, density: Float64, seed: Int,
) raises -> List[RefPose]:
    """`density` camera poses per cubic metre, uniform over the cells set in
    `mask` (`navigable_cells`), the height band, and the yaw and pitch ranges.

    Uniform in ANGLE, as a pan and tilt mount is driven; the paper names an
    orientation range and no law. For a density that varies over the room, call
    this once per region with that region's mask.
    """
    if len(mask) != grid.nx * grid.ny:
        raise Error("sample_poses: a mask of " + String(len(mask)) + " cells for a "
                    + String(grid.nx) + " x " + String(grid.ny) + " grid")
    if band.z_hi <= band.z_lo:
        raise Error("sample_poses: an empty height band (the count is per cubic metre)")
    if band.yaw_hi < band.yaw_lo or band.pitch_hi < band.pitch_lo:
        raise Error("sample_poses: a yaw or pitch range with its bounds swapped")
    if density < 0.0:
        raise Error("sample_poses: a negative density")
    var cells = List[Int]()
    for c in range(len(mask)):
        if mask[c]:
            cells.append(c)
    var n = pose_count(density, Float64(len(cells)) * grid.res * grid.res, band)
    var out = List[RefPose]()
    var s64 = UInt64(seed)
    for s in range(n):
        var u = lidar_uniforms[DType.float64](s64, s, 0, 0)
        var v = lidar_uniforms[DType.float64](s64, s, 1, 0)
        var w = lidar_uniforms[DType.float64](s64, s, 2, 0)
        # 48 bits for the cell, so a map of any size is drawn from evenly
        var pick = (Int(w[0] * 16777216.0) * 16777216 + Int(w[1] * 16777216.0)) % len(cells)
        var c = cells[pick]
        var i = c % grid.nx
        var j = c // grid.nx
        out.append(RefPose(
            grid.x0 + (Float64(i) + u[0]) * grid.res,
            grid.y0 + (Float64(j) + u[1]) * grid.res,
            band.z_lo + u[2] * (band.z_hi - band.z_lo),
            band.yaw_lo + v[0] * (band.yaw_hi - band.yaw_lo),
            band.pitch_lo + v[1] * (band.pitch_hi - band.pitch_lo),
        ))
    return out^
