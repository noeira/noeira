"""Physics3D v2 collision primitives - Pure collision detection functions.

These are GPU-compatible, stateless collision functions that don't perform I/O.
They compute collision geometry (distance, contact point, normal) for primitive pairs.

Following MuJoCo conventions:
- dist: Signed distance (negative = penetration, positive = gap)
- contact: Midpoint between closest surface points
- normal: Points from body A to body B

Phase 3: sphere-sphere and sphere-plane primitives.
Phase 6: Added tangent basis computation for friction.
Phase 8: Added capsule primitives (capsule-plane, capsule-sphere, capsule-capsule).
Phase 9: Added box primitives (box-plane, box-sphere, box-capsule, box-box).
"""

from std.math import sqrt


# =============================================================================
# Quaternion Helpers (for rotating capsule axis to world frame)
# =============================================================================


@always_inline
def rotate_vector_by_quat[
    DTYPE: DType
](
    vx: Scalar[DTYPE],
    vy: Scalar[DTYPE],
    vz: Scalar[DTYPE],
    qx: Scalar[DTYPE],
    qy: Scalar[DTYPE],
    qz: Scalar[DTYPE],
    qw: Scalar[DTYPE],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """Rotate a vector by a quaternion.

    Uses the formula: v' = q * v * q^(-1)
    Optimized form avoiding full quaternion multiplication.

    Args:
        vx: Vector to rotate x.
        vy: Vector to rotate y.
        vz: Vector to rotate z.
        qx: Unit quaternion x.
        qy: Unit quaternion y.
        qz: Unit quaternion z.
        qw: Unit quaternion w.

    Returns:
        Rotated vector (rx, ry, rz).
    """
    # t = 2 * cross(q.xyz, v)
    var tx = Scalar[DTYPE](2.0) * (qy * vz - qz * vy)
    var ty = Scalar[DTYPE](2.0) * (qz * vx - qx * vz)
    var tz = Scalar[DTYPE](2.0) * (qx * vy - qy * vx)

    # result = v + q.w * t + cross(q.xyz, t)
    var rx = vx + qw * tx + (qy * tz - qz * ty)
    var ry = vy + qw * ty + (qz * tx - qx * tz)
    var rz = vz + qw * tz + (qx * ty - qy * tx)

    return (rx, ry, rz)


@always_inline
def rotate_vector_by_quat_inverse[
    DTYPE: DType
](
    vx: Scalar[DTYPE],
    vy: Scalar[DTYPE],
    vz: Scalar[DTYPE],
    qx: Scalar[DTYPE],
    qy: Scalar[DTYPE],
    qz: Scalar[DTYPE],
    qw: Scalar[DTYPE],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """Rotate a vector by the inverse (conjugate) of a quaternion.

    For unit quaternions, q^(-1) = q* = (-qx, -qy, -qz, qw).
    This transforms from world frame to local frame.

    Args:
        vx: Vector to rotate x.
        vy: Vector to rotate y.
        vz: Vector to rotate z.
        qx: Unit quaternion x.
        qy: Unit quaternion y.
        qz: Unit quaternion z.
        qw: Unit quaternion w.

    Returns:
        Rotated vector (rx, ry, rz) in local frame.
    """
    # Use conjugate: negate the vector part
    return rotate_vector_by_quat(vx, vy, vz, -qx, -qy, -qz, qw)


@always_inline
def compute_tangent_basis[
    DTYPE: DType
](
    nx: Scalar[DTYPE],
    ny: Scalar[DTYPE],
    nz: Scalar[DTYPE],
) -> Tuple[
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],  # t1
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],  # t2
]:
    """Compute two orthonormal tangent vectors from contact normal.

    Uses Gram-Schmidt: pick axis least parallel to n, cross to get t1,
    cross again to get t2.

    Args:
        nx: Contact normal x.
        ny: Contact normal y.
        nz: Contact normal z.

    Returns:
        Tuple of (t1x, t1y, t1z, t2x, t2y, t2z) - two orthonormal tangent vectors.
    """
    # Find axis least parallel to normal
    var ax: Scalar[DTYPE]
    var ay: Scalar[DTYPE]
    var az: Scalar[DTYPE]

    var abs_nx = abs(nx)
    var abs_ny = abs(ny)
    var abs_nz = abs(nz)

    if abs_nx < abs_ny and abs_nx < abs_nz:
        ax = Scalar[DTYPE](1.0)
        ay = Scalar[DTYPE](0.0)
        az = Scalar[DTYPE](0.0)
    elif abs_ny < abs_nz:
        ax = Scalar[DTYPE](0.0)
        ay = Scalar[DTYPE](1.0)
        az = Scalar[DTYPE](0.0)
    else:
        ax = Scalar[DTYPE](0.0)
        ay = Scalar[DTYPE](0.0)
        az = Scalar[DTYPE](1.0)

    # t1 = normalize(a - (a·n)*n) using Gram-Schmidt
    var dot = ax * nx + ay * ny + az * nz
    var t1x = ax - dot * nx
    var t1y = ay - dot * ny
    var t1z = az - dot * nz
    var t1_len = sqrt(t1x * t1x + t1y * t1y + t1z * t1z)

    # Normalize t1
    if t1_len > Scalar[DTYPE](1e-10):
        t1x = t1x / t1_len
        t1y = t1y / t1_len
        t1z = t1z / t1_len
    else:
        # Degenerate case: use fallback
        t1x = Scalar[DTYPE](1.0)
        t1y = Scalar[DTYPE](0.0)
        t1z = Scalar[DTYPE](0.0)

    # t2 = n × t1 (already normalized since n and t1 are unit vectors)
    var t2x = ny * t1z - nz * t1y
    var t2y = nz * t1x - nx * t1z
    var t2z = nx * t1y - ny * t1x

    return (t1x, t1y, t1z, t2x, t2y, t2z)


@always_inline
def sphere_sphere[
    DTYPE: DType
](
    pos1_x: Scalar[DTYPE],
    pos1_y: Scalar[DTYPE],
    pos1_z: Scalar[DTYPE],
    radius1: Scalar[DTYPE],
    pos2_x: Scalar[DTYPE],
    pos2_y: Scalar[DTYPE],
    pos2_z: Scalar[DTYPE],
    radius2: Scalar[DTYPE],
) -> Tuple[
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
]:
    """Sphere-sphere collision detection (MuJoCo-style).

    Args:
        pos1_x: Sphere 1 center x.
        pos1_y: Sphere 1 center y.
        pos1_z: Sphere 1 center z.
        radius1: Radius of sphere 1.
        pos2_x: Sphere 2 center x.
        pos2_y: Sphere 2 center y.
        pos2_z: Sphere 2 center z.
        radius2: Radius of sphere 2.

    Returns:
        Tuple of (dist, contact_x, contact_y, contact_z, normal_x, normal_y, normal_z):
        - dist: Signed distance (negative = penetration).
        - contact: Midpoint between surfaces.
        - normal: Unit vector pointing from sphere1 to sphere2.
    """
    # Vector from sphere1 center to sphere2 center
    var dx = pos2_x - pos1_x
    var dy = pos2_y - pos1_y
    var dz = pos2_z - pos1_z
    var center_dist = sqrt(dx * dx + dy * dy + dz * dz)

    # Surface distance (negative = penetrating)
    var dist = center_dist - (radius1 + radius2)

    # Normal vector (from sphere1 to sphere2)
    var nx: Scalar[DTYPE]
    var ny: Scalar[DTYPE]
    var nz: Scalar[DTYPE]

    if center_dist > Scalar[DTYPE](1e-10):
        var inv_dist = Scalar[DTYPE](1.0) / center_dist
        nx = dx * inv_dist
        ny = dy * inv_dist
        nz = dz * inv_dist
    else:
        # Degenerate case: spheres at same position
        # Use arbitrary normal (x-axis)
        nx = Scalar[DTYPE](1.0)
        ny = Scalar[DTYPE](0.0)
        nz = Scalar[DTYPE](0.0)

    # Contact position: midpoint between surface points
    # Surface point on sphere1 = pos1 + normal * radius1
    # Surface point on sphere2 = pos2 - normal * radius2
    # Midpoint = pos1 + normal * (radius1 + dist/2)
    var half_dist = Scalar[DTYPE](0.5) * dist
    var contact_x = pos1_x + nx * (radius1 + half_dist)
    var contact_y = pos1_y + ny * (radius1 + half_dist)
    var contact_z = pos1_z + nz * (radius1 + half_dist)

    return (dist, contact_x, contact_y, contact_z, nx, ny, nz)


@always_inline
def sphere_plane[
    DTYPE: DType
](
    sphere_x: Scalar[DTYPE],
    sphere_y: Scalar[DTYPE],
    sphere_z: Scalar[DTYPE],
    radius: Scalar[DTYPE],
    ground_z: Scalar[DTYPE],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """Sphere-plane collision detection (ground plane with normal = +Z).

    Args:
        sphere_x: Sphere center x.
        sphere_y: Sphere center y.
        sphere_z: Sphere center z.
        radius: Radius of the sphere.
        ground_z: Z-height of the ground plane.

    Returns:
        Tuple of (dist, contact_x, contact_y, contact_z):
        - dist: Signed distance from sphere surface to plane (negative = penetration).
        - contact: Point on the ground plane directly below sphere center.
    """
    # Distance from sphere surface to ground
    var dist = (sphere_z - ground_z) - radius

    # Contact point is on the ground, directly below sphere center
    var contact_x = sphere_x
    var contact_y = sphere_y
    var contact_z = ground_z

    return (dist, contact_x, contact_y, contact_z)


@always_inline
def ellipsoid_plane[
    DTYPE: DType
](
    center_x: Scalar[DTYPE],
    center_y: Scalar[DTYPE],
    center_z: Scalar[DTYPE],
    qx: Scalar[DTYPE],
    qy: Scalar[DTYPE],
    qz: Scalar[DTYPE],
    qw: Scalar[DTYPE],
    rx: Scalar[DTYPE],
    ry: Scalar[DTYPE],
    rz: Scalar[DTYPE],
    ground_z: Scalar[DTYPE],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """Ellipsoid-plane collision (ground plane with normal = +Z).

    MuJoCo routes plane x ellipsoid through `mjc_PlaneConvex`, which asks the
    convex geom for its SUPPORT POINT along -normal and reports that single
    deepest point. An ellipsoid's support point is closed-form, so no ccd is
    needed here.

    For the ellipsoid `{c + R A u : |u| <= 1}` with `A = diag(rx, ry, rz)`,
    the support along a world direction `w` is

        d     = R^T w
        point = c + R (A^2 d) / |A d|

    Taking `w = (0, 0, -1)` maximises `-z`, i.e. finds the LOWEST point of the
    ellipsoid, and `dist = point_z - ground_z` is then the exact analogue of
    `sphere_plane`'s `(center_z - radius) - ground_z`.

    A smooth strictly-convex surface touches a plane at one point, so one
    contact is the whole story — unlike `box_plane`, which reports up to four.

    Args:
        center_x: Ellipsoid centre x.
        center_y: Ellipsoid centre y.
        center_z: Ellipsoid centre z.
        qx: Orientation quaternion x.
        qy: Orientation quaternion y.
        qz: Orientation quaternion z.
        qw: Orientation quaternion w.
        rx: Semi-axis along local x.
        ry: Semi-axis along local y.
        rz: Semi-axis along local z.
        ground_z: Z-height of the ground plane.

    Returns:
        Tuple of (dist, contact_x, contact_y, contact_z), matching
        `sphere_plane`: dist is signed (negative = penetration) and the
        contact point sits midway across the gap.
    """
    # d = R^T * (0, 0, -1)
    var d = rotate_vector_by_quat_inverse[DTYPE](
        Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](-1),
        qx, qy, qz, qw,
    )
    var ax = rx * d[0]
    var ay = ry * d[1]
    var az = rz * d[2]
    var norm = sqrt(ax * ax + ay * ay + az * az)
    # Degenerate only if a semi-axis is zero; fall back to the centre so the
    # caller still gets a finite, obviously-non-penetrating distance.
    if norm <= Scalar[DTYPE](1e-15):
        return (center_z - ground_z, center_x, center_y, ground_z)
    var inv = Scalar[DTYPE](1) / norm
    # R * (A^2 d) / |A d|
    var off = rotate_vector_by_quat[DTYPE](
        rx * ax * inv, ry * ay * inv, rz * az * inv,
        qx, qy, qz, qw,
    )
    var px = center_x + off[0]
    var py = center_y + off[1]
    var pz = center_z + off[2]

    var dist = pz - ground_z
    return (dist, px, py, ground_z + dist * Scalar[DTYPE](0.5))


# =============================================================================
# Capsule Collision Primitives (Phase 8)
# =============================================================================


@always_inline
def capsule_plane[
    DTYPE: DType
](
    # Capsule center and orientation
    cap_x: Scalar[DTYPE],
    cap_y: Scalar[DTYPE],
    cap_z: Scalar[DTYPE],
    cap_qx: Scalar[DTYPE],
    cap_qy: Scalar[DTYPE],
    cap_qz: Scalar[DTYPE],
    cap_qw: Scalar[DTYPE],
    half_length: Scalar[DTYPE],
    radius: Scalar[DTYPE],
    # Plane (horizontal at ground_z)
    ground_z: Scalar[DTYPE],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """Capsule-plane collision detection (ground plane with normal = +Z).

    A capsule is a cylinder with hemispherical caps. Its axis is along the local Z-axis.

    Algorithm:
    1. Compute capsule endpoints in world frame by rotating local Z-axis by quaternion
    2. Find lowest endpoint (or both if horizontal)
    3. Compute distance from lowest point's sphere surface to plane

    Args:
        cap_x: Capsule center x.
        cap_y: Capsule center y.
        cap_z: Capsule center z.
        cap_qx: Capsule orientation x.
        cap_qy: Capsule orientation y.
        cap_qz: Capsule orientation z.
        cap_qw: Capsule orientation w.
        half_length: Half-length of the cylindrical part.
        radius: Radius of the capsule.
        ground_z: Z-height of the ground plane.

    Returns:
        Tuple of (dist, contact_x, contact_y, contact_z):
        - dist: Signed distance from capsule surface to plane (negative = penetration).
        - contact: Contact point on the ground plane.
    """
    # Local Z-axis of capsule (before rotation)
    var local_z_x = Scalar[DTYPE](0.0)
    var local_z_y = Scalar[DTYPE](0.0)
    var local_z_z = Scalar[DTYPE](1.0)

    # Rotate local Z-axis to world frame to get capsule axis direction
    var axis = rotate_vector_by_quat(
        local_z_x, local_z_y, local_z_z, cap_qx, cap_qy, cap_qz, cap_qw
    )
    var ax = axis[0]
    var ay = axis[1]
    var az = axis[2]

    # Capsule endpoints in world frame
    # endpoint1 = center + axis * half_length
    # endpoint2 = center - axis * half_length
    var ep1_x = cap_x + ax * half_length
    var ep1_y = cap_y + ay * half_length
    var ep1_z = cap_z + az * half_length

    var ep2_x = cap_x - ax * half_length
    var ep2_y = cap_y - ay * half_length
    var ep2_z = cap_z - az * half_length

    # Find the lowest endpoint (minimum z)
    var lowest_x: Scalar[DTYPE]
    var lowest_y: Scalar[DTYPE]
    var lowest_z: Scalar[DTYPE]

    if ep1_z <= ep2_z:
        lowest_x = ep1_x
        lowest_y = ep1_y
        lowest_z = ep1_z
    else:
        lowest_x = ep2_x
        lowest_y = ep2_y
        lowest_z = ep2_z

    # Signed distance from lowest sphere surface to ground
    var dist = (lowest_z - ground_z) - radius

    # Contact point is on ground, below the lowest endpoint
    var contact_x = lowest_x
    var contact_y = lowest_y
    var contact_z = ground_z

    return (dist, contact_x, contact_y, contact_z)


@always_inline
def capsule_sphere[
    DTYPE: DType
](
    # Capsule
    cap_x: Scalar[DTYPE],
    cap_y: Scalar[DTYPE],
    cap_z: Scalar[DTYPE],
    cap_qx: Scalar[DTYPE],
    cap_qy: Scalar[DTYPE],
    cap_qz: Scalar[DTYPE],
    cap_qw: Scalar[DTYPE],
    cap_half_len: Scalar[DTYPE],
    cap_radius: Scalar[DTYPE],
    # Sphere
    sph_x: Scalar[DTYPE],
    sph_y: Scalar[DTYPE],
    sph_z: Scalar[DTYPE],
    sph_radius: Scalar[DTYPE],
) -> Tuple[
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
]:
    """Capsule-sphere collision detection.

    Algorithm:
    1. Project sphere center onto capsule axis (clamped to segment)
    2. Compute distance from projection point to sphere center
    3. Treat as sphere-sphere collision between the projection point
       (with cap_radius) and the sphere.

    Args:
        cap_x: Capsule center x.
        cap_y: Capsule center y.
        cap_z: Capsule center z.
        cap_qx: Capsule orientation x.
        cap_qy: Capsule orientation y.
        cap_qz: Capsule orientation z.
        cap_qw: Capsule orientation w.
        cap_half_len: Half-length of the cylindrical part.
        cap_radius: Radius of the capsule.
        sph_x: Sphere center x.
        sph_y: Sphere center y.
        sph_z: Sphere center z.
        sph_radius: Radius of the sphere.

    Returns:
        Tuple of (dist, contact_x, contact_y, contact_z, normal_x, normal_y, normal_z):
        - dist: Signed distance (negative = penetration).
        - contact: Midpoint between surfaces.
        - normal: Unit vector pointing from capsule to sphere.
    """
    # Get capsule axis in world frame
    var axis = rotate_vector_by_quat(
        Scalar[DTYPE](0.0),
        Scalar[DTYPE](0.0),
        Scalar[DTYPE](1.0),
        cap_qx,
        cap_qy,
        cap_qz,
        cap_qw,
    )
    var ax = axis[0]
    var ay = axis[1]
    var az = axis[2]

    # Vector from capsule center to sphere center
    var dx = sph_x - cap_x
    var dy = sph_y - cap_y
    var dz = sph_z - cap_z

    # Project onto capsule axis: t = dot(d, axis), clamped to [-half_len, half_len]
    var t = dx * ax + dy * ay + dz * az

    # Clamp t to the capsule segment
    if t < -cap_half_len:
        t = -cap_half_len
    elif t > cap_half_len:
        t = cap_half_len

    # Closest point on capsule axis to sphere center
    var closest_x = cap_x + ax * t
    var closest_y = cap_y + ay * t
    var closest_z = cap_z + az * t

    # Now treat as sphere-sphere: closest point with cap_radius vs sphere
    return sphere_sphere(
        closest_x,
        closest_y,
        closest_z,
        cap_radius,
        sph_x,
        sph_y,
        sph_z,
        sph_radius,
    )


@always_inline
def _closest_points_line_segments[
    DTYPE: DType
](
    # Segment 1: p1 to p1 + d1
    p1_x: Scalar[DTYPE],
    p1_y: Scalar[DTYPE],
    p1_z: Scalar[DTYPE],
    d1_x: Scalar[DTYPE],
    d1_y: Scalar[DTYPE],
    d1_z: Scalar[DTYPE],
    # Segment 2: p2 to p2 + d2
    p2_x: Scalar[DTYPE],
    p2_y: Scalar[DTYPE],
    p2_z: Scalar[DTYPE],
    d2_x: Scalar[DTYPE],
    d2_y: Scalar[DTYPE],
    d2_z: Scalar[DTYPE],
) -> Tuple[
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
]:
    """Find closest points between two line segments.

    Segment 1: P1(s) = p1 + s * d1, s in [0, 1]
    Segment 2: P2(t) = p2 + t * d2, t in [0, 1]

    Uses the algorithm from Real-Time Collision Detection by Christer Ericson.

    Returns:
        Tuple of (c1_x, c1_y, c1_z, c2_x, c2_y, c2_z):
        - c1: Closest point on segment 1
        - c2: Closest point on segment 2
    """
    var EPSILON = Scalar[DTYPE](1e-10)

    # r = p1 - p2
    var r_x = p1_x - p2_x
    var r_y = p1_y - p2_y
    var r_z = p1_z - p2_z

    # Dot products
    var a = d1_x * d1_x + d1_y * d1_y + d1_z * d1_z  # |d1|^2
    var e = d2_x * d2_x + d2_y * d2_y + d2_z * d2_z  # |d2|^2
    var f = d2_x * r_x + d2_y * r_y + d2_z * r_z  # dot(d2, r)

    var s: Scalar[DTYPE]
    var t: Scalar[DTYPE]

    # Check if both segments degenerate into points
    if a <= EPSILON and e <= EPSILON:
        s = Scalar[DTYPE](0.0)
        t = Scalar[DTYPE](0.0)
    elif a <= EPSILON:
        # First segment degenerates into a point
        s = Scalar[DTYPE](0.0)
        t = f / e
        if t < Scalar[DTYPE](0.0):
            t = Scalar[DTYPE](0.0)
        elif t > Scalar[DTYPE](1.0):
            t = Scalar[DTYPE](1.0)
    elif e <= EPSILON:
        # Second segment degenerates into a point
        t = Scalar[DTYPE](0.0)
        var c = d1_x * r_x + d1_y * r_y + d1_z * r_z  # dot(d1, r)
        s = -c / a
        if s < Scalar[DTYPE](0.0):
            s = Scalar[DTYPE](0.0)
        elif s > Scalar[DTYPE](1.0):
            s = Scalar[DTYPE](1.0)
    else:
        # General non-degenerate case
        var b = d1_x * d2_x + d1_y * d2_y + d1_z * d2_z  # dot(d1, d2)
        var c = d1_x * r_x + d1_y * r_y + d1_z * r_z  # dot(d1, r)
        var denom = a * e - b * b

        # If segments not parallel, compute closest point on L1 to L2
        if denom > EPSILON:
            s = (b * f - c * e) / denom
            if s < Scalar[DTYPE](0.0):
                s = Scalar[DTYPE](0.0)
            elif s > Scalar[DTYPE](1.0):
                s = Scalar[DTYPE](1.0)
        else:
            # Parallel segments: pick arbitrary point
            s = Scalar[DTYPE](0.0)

        # Compute point on L2 closest to S1(s)
        t = (b * s + f) / e

        # Clamp t and recompute s if needed
        if t < Scalar[DTYPE](0.0):
            t = Scalar[DTYPE](0.0)
            s = -c / a
            if s < Scalar[DTYPE](0.0):
                s = Scalar[DTYPE](0.0)
            elif s > Scalar[DTYPE](1.0):
                s = Scalar[DTYPE](1.0)
        elif t > Scalar[DTYPE](1.0):
            t = Scalar[DTYPE](1.0)
            s = (b - c) / a
            if s < Scalar[DTYPE](0.0):
                s = Scalar[DTYPE](0.0)
            elif s > Scalar[DTYPE](1.0):
                s = Scalar[DTYPE](1.0)

    # Compute closest points
    var c1_x = p1_x + d1_x * s
    var c1_y = p1_y + d1_y * s
    var c1_z = p1_z + d1_z * s

    var c2_x = p2_x + d2_x * t
    var c2_y = p2_y + d2_y * t
    var c2_z = p2_z + d2_z * t

    return (c1_x, c1_y, c1_z, c2_x, c2_y, c2_z)


@always_inline
def capsule_capsule[
    DTYPE: DType
](
    # Capsule A
    a_x: Scalar[DTYPE],
    a_y: Scalar[DTYPE],
    a_z: Scalar[DTYPE],
    a_qx: Scalar[DTYPE],
    a_qy: Scalar[DTYPE],
    a_qz: Scalar[DTYPE],
    a_qw: Scalar[DTYPE],
    a_half_len: Scalar[DTYPE],
    a_radius: Scalar[DTYPE],
    # Capsule B
    b_x: Scalar[DTYPE],
    b_y: Scalar[DTYPE],
    b_z: Scalar[DTYPE],
    b_qx: Scalar[DTYPE],
    b_qy: Scalar[DTYPE],
    b_qz: Scalar[DTYPE],
    b_qw: Scalar[DTYPE],
    b_half_len: Scalar[DTYPE],
    b_radius: Scalar[DTYPE],
) -> Tuple[
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
]:
    """Capsule-capsule collision detection.

    Algorithm:
    1. Compute capsule axes in world frame
    2. Find closest points between the two line segments (capsule axes)
    3. Treat as sphere-sphere collision between the closest points

    Args:
        a_x: Capsule A center x.
        a_y: Capsule A center y.
        a_z: Capsule A center z.
        a_qx: Capsule A orientation x.
        a_qy: Capsule A orientation y.
        a_qz: Capsule A orientation z.
        a_qw: Capsule A orientation w.
        a_half_len: Half-length of capsule A.
        a_radius: Radius of capsule A.
        b_x: Capsule B center x.
        b_y: Capsule B center y.
        b_z: Capsule B center z.
        b_qx: Capsule B orientation x.
        b_qy: Capsule B orientation y.
        b_qz: Capsule B orientation z.
        b_qw: Capsule B orientation w.
        b_half_len: Half-length of capsule B.
        b_radius: Radius of capsule B.

    ⚠ THE NARROW PHASES DO NOT CALL THIS. `mjraw_CapsuleCapsule` emits TWO
    points when the axes are parallel, and this returns one; both contact
    detectors go through `capsule_capsule_manifold` below. This stays as the
    plain single-point query — it is on the package's public surface and it is
    what `cylinder_capsule` and the tools want.

    Returns:
        Tuple of (dist, contact_x, contact_y, contact_z, normal_x, normal_y, normal_z):
        - dist: Signed distance (negative = penetration).
        - contact: Midpoint between surfaces.
        - normal: Unit vector pointing from capsule A to capsule B.
    """
    # Get capsule A axis in world frame
    var axis_a = rotate_vector_by_quat(
        Scalar[DTYPE](0.0),
        Scalar[DTYPE](0.0),
        Scalar[DTYPE](1.0),
        a_qx,
        a_qy,
        a_qz,
        a_qw,
    )
    var a_ax = axis_a[0]
    var a_ay = axis_a[1]
    var a_az = axis_a[2]

    # Get capsule B axis in world frame
    var axis_b = rotate_vector_by_quat(
        Scalar[DTYPE](0.0),
        Scalar[DTYPE](0.0),
        Scalar[DTYPE](1.0),
        b_qx,
        b_qy,
        b_qz,
        b_qw,
    )
    var b_ax = axis_b[0]
    var b_ay = axis_b[1]
    var b_az = axis_b[2]

    # Capsule A segment: from (center - axis*half_len) to (center + axis*half_len)
    # P1 = a_center - a_axis * a_half_len
    # d1 = 2 * a_axis * a_half_len
    var p1_x = a_x - a_ax * a_half_len
    var p1_y = a_y - a_ay * a_half_len
    var p1_z = a_z - a_az * a_half_len

    var d1_x = Scalar[DTYPE](2.0) * a_ax * a_half_len
    var d1_y = Scalar[DTYPE](2.0) * a_ay * a_half_len
    var d1_z = Scalar[DTYPE](2.0) * a_az * a_half_len

    # Capsule B segment
    var p2_x = b_x - b_ax * b_half_len
    var p2_y = b_y - b_ay * b_half_len
    var p2_z = b_z - b_az * b_half_len

    var d2_x = Scalar[DTYPE](2.0) * b_ax * b_half_len
    var d2_y = Scalar[DTYPE](2.0) * b_ay * b_half_len
    var d2_z = Scalar[DTYPE](2.0) * b_az * b_half_len

    # Find closest points on the two line segments
    var closest = _closest_points_line_segments(
        p1_x, p1_y, p1_z, d1_x, d1_y, d1_z, p2_x, p2_y, p2_z, d2_x, d2_y, d2_z
    )

    var c1_x = closest[0]
    var c1_y = closest[1]
    var c1_z = closest[2]
    var c2_x = closest[3]
    var c2_y = closest[4]
    var c2_z = closest[5]

    # The two closest points can COINCIDE — the capsule centrelines cross —
    # and then the separation direction is genuinely undefined and has to be
    # chosen by a rule. MuJoCo's rule lives in `mjraw_SphereSphere`
    # (`engine_collision_primitive.c:261-268`), which is what its
    # `mjraw_CapsuleCapsule` reduces to:
    #
    #     if (len < mjMINVAL) { cross(axis1, axis2); mju_normalize3(...); }
    #
    # i.e. CROSS OF THE TWO CAPSULE AXES first, and — because `mju_normalize3`
    # rewrites a zero vector as (1,0,0) — plain +x when the axes are parallel.
    #
    # ⚠ THIS USED TO PICK `centre_B - centre_A` INSTEAD, deliberately, with the
    # rationale that a cross-product normal is perpendicular to a planar arm's
    # motion plane so "no DOF can resolve it". The comment above it claimed the
    # code matched `mjc_CapsuleCapsule`; it did the opposite. The rationale is
    # also wrong: an out-of-plane normal is not inert, it just means the pair
    # acts through its FRICTION rows instead of its normal row, which is
    # exactly what MuJoCo does. Keeping the normal in-plane changes the
    # constraint COST, so the solver converges to a different minimiser —
    # measured on dm_control manipulator `bring_peg` with the hand closed on
    # itself (thumb2 x finger2, axes crossing, dist exactly -(r1+r2)):
    # MuJoCo's normal is (0,1,0) and its normal-row Jacobian is ~0 (2.8e-18)
    # where ours was (-0.995, 0, 0.0998) and large. qacc[thumb] came out -3859
    # against MuJoCo's +1824 — a sign flip, and it read as a joint-LIMIT bug
    # (task #41) for a whole arc because the limit row then correctly reports
    # itself satisfied at the wrong minimiser.
    var dx = c2_x - c1_x
    var dy = c2_y - c1_y
    var dz = c2_z - c1_z
    var center_dist_sq = dx * dx + dy * dy + dz * dz

    if center_dist_sq < Scalar[DTYPE](1e-16):
        var nx = a_ay * b_az - a_az * b_ay
        var ny = a_az * b_ax - a_ax * b_az
        var nz = a_ax * b_ay - a_ay * b_ax
        var nlen = sqrt(nx * nx + ny * ny + nz * nz)
        if nlen < Scalar[DTYPE](1e-15):
            # `mju_normalize3` on a zero vector — parallel axes.
            nx = Scalar[DTYPE](1)
            ny = Scalar[DTYPE](0)
            nz = Scalar[DTYPE](0)
        else:
            var inv_nlen = Scalar[DTYPE](1.0) / nlen
            nx *= inv_nlen
            ny *= inv_nlen
            nz *= inv_nlen

        # `mjraw_SphereSphere`'s own point and depth at coincident centres:
        # dist = -(r1 + r2), pos = p1 + n * (r1 + dist/2).
        var dist = -(a_radius + b_radius)
        var off = a_radius + dist * Scalar[DTYPE](0.5)
        return (
            dist,
            c1_x + nx * off,
            c1_y + ny * off,
            c1_z + nz * off,
            nx,
            ny,
            nz,
        )

    # Normal case: treat as sphere-sphere between the closest points
    return sphere_sphere(c1_x, c1_y, c1_z, a_radius, c2_x, c2_y, c2_z, b_radius)


# ⚠ TWO, NOT ONE. `mjraw_CapsuleCapsule` emits a SECOND point when the two
# axes are parallel: one closest pair is then not unique. Two parallel capsules
# resting on each other over a segment are exactly the case one point cannot
# express — the same reason `CB_MAX_POINTS` is 2.
comptime CC_MAX_POINTS: Int = 2


@always_inline
def _cc_sphere_sphere[
    DTYPE: DType
](
    margin: Scalar[DTYPE],
    p1x: Scalar[DTYPE], p1y: Scalar[DTYPE], p1z: Scalar[DTYPE],
    r1: Scalar[DTYPE],
    a1x: Scalar[DTYPE], a1y: Scalar[DTYPE], a1z: Scalar[DTYPE],
    p2x: Scalar[DTYPE], p2y: Scalar[DTYPE], p2z: Scalar[DTYPE],
    r2: Scalar[DTYPE],
    a2x: Scalar[DTYPE], a2y: Scalar[DTYPE], a2z: Scalar[DTYPE],
    slot: Int,
    mut dist_out: Array[Scalar[DTYPE], CC_MAX_POINTS],
    mut pos_out: Array[Scalar[DTYPE], 3 * CC_MAX_POINTS],
    mut normal_out: Array[Scalar[DTYPE], 3 * CC_MAX_POINTS],
) -> Int:
    """`mjraw_SphereSphere` writing into `slot`. Returns 0 or 1.

    ⚠ IT REJECTS ON `margin`, and that rejection is what makes the parallel
    branch's four-candidate search terminate — `mjraw_CapsuleCapsule` counts
    the points that came back, not the ones it asked for.

    `a1`/`a2` are the two geoms' UNIT z axes, used only when the two centres
    coincide: MuJoCo takes their cross product and then `mju_normalize3`,
    which rewrites a zero vector as `(1, 0, 0)`.
    """
    comptime MINV = Scalar[DTYPE](1e-15)
    var dx = p1x - p2x
    var dy = p1y - p2y
    var dz = p1z - p2z
    var cd_sq = dx * dx + dy * dy + dz * dz
    var min_dist = margin + r1 + r2
    if cd_sq > min_dist * min_dist:
        return 0

    var dist = sqrt(cd_sq) - r1 - r2
    var nx = p2x - p1x
    var ny = p2y - p1y
    var nz = p2z - p1z
    var ln = sqrt(nx * nx + ny * ny + nz * nz)
    if ln >= MINV:
        nx /= ln
        ny /= ln
        nz /= ln
    else:
        nx = a1y * a2z - a1z * a2y
        ny = a1z * a2x - a1x * a2z
        nz = a1x * a2y - a1y * a2x
        var cl = sqrt(nx * nx + ny * ny + nz * nz)
        if cl >= MINV:
            nx /= cl
            ny /= cl
            nz /= cl
        else:
            nx = Scalar[DTYPE](1)
            ny = Scalar[DTYPE](0)
            nz = Scalar[DTYPE](0)

    var off = r1 + dist * Scalar[DTYPE](0.5)
    dist_out[slot] = dist
    pos_out[3 * slot + 0] = p1x + nx * off
    pos_out[3 * slot + 1] = p1y + ny * off
    pos_out[3 * slot + 2] = p1z + nz * off
    normal_out[3 * slot + 0] = nx
    normal_out[3 * slot + 1] = ny
    normal_out[3 * slot + 2] = nz
    return 1


@always_inline
def _cc_clip01[DTYPE: DType](x: Scalar[DTYPE]) -> Scalar[DTYPE]:
    """`mju_clip(x, 0, 1)`."""
    if x < Scalar[DTYPE](0):
        return Scalar[DTYPE](0)
    if x > Scalar[DTYPE](1):
        return Scalar[DTYPE](1)
    return x


@always_inline
def _cc_clamp_seg[DTYPE: DType](
    mut w: Array[Scalar[DTYPE], 4], at: Int,
    s: Scalar[DTYPE], t: Scalar[DTYPE], s0: Scalar[DTYPE], s1: Scalar[DTYPE],
):
    """`clampSeg`: clamp `t` to [0, 1] and recompute `s` on segment AB (`s0`
    at t = 0, `s1` at t = 1). Writes the pair at `w[at]`, `w[at + 1]`."""
    if t < Scalar[DTYPE](0):
        w[at] = _cc_clip01[DTYPE](s0)
        w[at + 1] = Scalar[DTYPE](0)
    elif t > Scalar[DTYPE](1):
        w[at] = _cc_clip01[DTYPE](s1)
        w[at + 1] = Scalar[DTYPE](1)
    else:
        w[at] = s
        w[at + 1] = t


@always_inline
def seg_weights[DTYPE: DType](
    mut w: Array[Scalar[DTYPE], 4],
    ax: Scalar[DTYPE], ay: Scalar[DTYPE], az: Scalar[DTYPE],
    bx: Scalar[DTYPE], by: Scalar[DTYPE], bz: Scalar[DTYPE],
    cx: Scalar[DTYPE], cy: Scalar[DTYPE], cz: Scalar[DTYPE],
    dx: Scalar[DTYPE], dy: Scalar[DTYPE], dz: Scalar[DTYPE],
) -> Int:
    """`mjc_segWeights` (MuJoCo 4, `engine_collision_primitive.c`): the
    weights `w = {s1, t1, s2, t2}` in [0, 1] of the closest points
    `A + s (B - A)` on segment AB and `C + t (D - C)` on segment CD. Returns
    the number of pairs: 1, or 2 when the segments are parallel.

    ⚠ PARALLEL IS A RELATIVE TEST NOW: `|AB x CD|^2 <= 1e-8 |AB|^2 |CD|^2`,
    i.e. within 0.006 degrees. MuJoCo 3.12 tested the Gram determinant against
    `mjMINVAL` (1e-15), an absolute number that two finger capsules a few
    centimetres long only reached when exactly parallel.

    ⚠ AND THE DETERMINANT IS A CROSS PRODUCT'S NORM (Lagrange's identity),
    the solution a triple product (Binet-Cauchy): `ma mc - mb^2` cancels to
    nothing for near-parallel segments, which is what 3.16 fixed.

    The two parallel pairs are the ends of AB (s = 0, s = 1), each with its
    projection on CD, re-clamped by `_cc_clamp_seg`. 3.12 walked four
    candidates and kept the first two within the margin.
    """
    comptime MINV = Scalar[DTYPE](1e-15)
    comptime SIN2 = Scalar[DTYPE](1e-8)
    var abx = bx - ax
    var aby = by - ay
    var abz = bz - az
    var cdx = dx - cx
    var cdy = dy - cy
    var cdz = dz - cz
    var cax = ax - cx
    var cay = ay - cy
    var caz = az - cz
    var dot1 = abx * abx + aby * aby + abz * abz
    var dot2 = cdx * cdx + cdy * cdy + cdz * cdz
    var dot3 = cdx * cax + cdy * cay + cdz * caz
    var dot4 = abx * cax + aby * cay + abz * caz
    var dot5 = abx * cdx + aby * cdy + abz * cdz

    if dot1 <= MINV and dot2 <= MINV:
        w[0] = Scalar[DTYPE](0)
        w[1] = Scalar[DTYPE](0)
        return 1
    if dot1 <= MINV:
        w[0] = Scalar[DTYPE](0)
        w[1] = _cc_clip01[DTYPE](dot3 / dot2)
        return 1
    if dot2 <= MINV:
        w[0] = _cc_clip01[DTYPE](-dot4 / dot1)
        w[1] = Scalar[DTYPE](0)
        return 1

    # projections of C (t = 0) and D (t = 1) onto AB
    var s0 = -dot4 / dot1
    var s1 = (dot5 - dot4) / dot1
    var crx = aby * cdz - abz * cdy
    var cry = abz * cdx - abx * cdz
    var crz = abx * cdy - aby * cdx
    var det = crx * crx + cry * cry + crz * crz
    if det > SIN2 * dot1 * dot2:
        var ccx = cdy * caz - cdz * cay
        var ccy = cdz * cax - cdx * caz
        var ccz = cdx * cay - cdy * cax
        var s = _cc_clip01[DTYPE]((crx * ccx + cry * ccy + crz * ccz) / det)
        _cc_clamp_seg[DTYPE](w, 0, s, (dot5 * s + dot3) / dot2, s0, s1)
        return 1
    _cc_clamp_seg[DTYPE](w, 0, Scalar[DTYPE](0), dot3 / dot2, s0, s1)
    _cc_clamp_seg[DTYPE](w, 2, Scalar[DTYPE](1), (dot5 + dot3) / dot2, s0, s1)
    return 2


@always_inline
def capsule_capsule_manifold[
    DTYPE: DType
](
    a_x: Scalar[DTYPE], a_y: Scalar[DTYPE], a_z: Scalar[DTYPE],
    a_qx: Scalar[DTYPE], a_qy: Scalar[DTYPE], a_qz: Scalar[DTYPE],
    a_qw: Scalar[DTYPE],
    a_half_len: Scalar[DTYPE], a_radius: Scalar[DTYPE],
    b_x: Scalar[DTYPE], b_y: Scalar[DTYPE], b_z: Scalar[DTYPE],
    b_qx: Scalar[DTYPE], b_qy: Scalar[DTYPE], b_qz: Scalar[DTYPE],
    b_qw: Scalar[DTYPE],
    b_half_len: Scalar[DTYPE], b_radius: Scalar[DTYPE],
    margin: Scalar[DTYPE],
    mut dist_out: Array[Scalar[DTYPE], CC_MAX_POINTS],
    mut pos_out: Array[Scalar[DTYPE], 3 * CC_MAX_POINTS],
    mut normal_out: Array[Scalar[DTYPE], 3 * CC_MAX_POINTS],
) -> Int:
    """Full contact MANIFOLD for a capsule/capsule pair — up to TWO points.

    `mjraw_CapsuleCapsule` as MuJoCo 4 has it (`engine_collision_primitive.c`):
    the closest pair or pairs of the two axis segments (`seg_weights`), a
    sphere-sphere test at each. `capsule_capsule` above is a single point and
    stays for the callers that want a plain query; THIS is what the narrow
    phases use.

    ⚠ REWRITTEN FOR MuJoCo 4. The 3.12 routine solved a 2 x 2 system on axes
    scaled to [-1, 1] and, for parallel axes, walked four end candidates. On
    `i2rt_yam`'s two finger capsules the two versions give the same two points
    when the axes are exactly parallel and points 2.4 cm apart otherwise
    (`test_capsule_capsule_manifold_vs_mujoco`).

    Returns the number of points written. Normals point from capsule A to
    capsule B, matching `capsule_capsule`.
    """
    var ua = rotate_vector_by_quat(
        Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](1),
        a_qx, a_qy, a_qz, a_qw,
    )
    var ub = rotate_vector_by_quat(
        Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](1),
        b_qx, b_qy, b_qz, b_qw,
    )
    var x1x = ua[0] * a_half_len
    var x1y = ua[1] * a_half_len
    var x1z = ua[2] * a_half_len
    var x2x = ub[0] * b_half_len
    var x2y = ub[1] * b_half_len
    var x2z = ub[2] * b_half_len
    # the two segments' ends
    var p1x = a_x - x1x
    var p1y = a_y - x1y
    var p1z = a_z - x1z
    var p2x = a_x + x1x
    var p2y = a_y + x1y
    var p2z = a_z + x1z
    var q1x = b_x - x2x
    var q1y = b_y - x2y
    var q1z = b_z - x2z
    var q2x = b_x + x2x
    var q2y = b_y + x2y
    var q2z = b_z + x2z

    var w = Array[Scalar[DTYPE], 4](fill=Scalar[DTYPE](0))
    var n = seg_weights[DTYPE](
        w, p1x, p1y, p1z, p2x, p2y, p2z, q1x, q1y, q1z, q2x, q2y, q2z,
    )
    var ncon = 0
    for i in range(n):
        var s = w[2 * i]
        var t = w[2 * i + 1]
        ncon += _cc_sphere_sphere[DTYPE](
            margin,
            p1x + s * (p2x - p1x), p1y + s * (p2y - p1y), p1z + s * (p2z - p1z), a_radius,
            ua[0], ua[1], ua[2],
            q1x + t * (q2x - q1x), q1y + t * (q2y - q1y), q1z + t * (q2z - q1z), b_radius,
            ub[0], ub[1], ub[2],
            ncon, dist_out, pos_out, normal_out,
        )
    return ncon


# =============================================================================
# Cylinder Collision Primitives
# =============================================================================


@always_inline
def cylinder_plane[
    DTYPE: DType
](
    # Cylinder center and orientation
    cyl_x: Scalar[DTYPE],
    cyl_y: Scalar[DTYPE],
    cyl_z: Scalar[DTYPE],
    cyl_qx: Scalar[DTYPE],
    cyl_qy: Scalar[DTYPE],
    cyl_qz: Scalar[DTYPE],
    cyl_qw: Scalar[DTYPE],
    half_length: Scalar[DTYPE],
    radius: Scalar[DTYPE],
    # Plane (horizontal at ground_z)
    ground_z: Scalar[DTYPE],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """Cylinder-plane collision detection (ground plane with normal = +Z).

    Matching MuJoCo mjc_PlaneCylinder: tests rim points on both end-caps
    to find the lowest contact point. A cylinder differs from a capsule in that
    it has flat end-caps (no hemispherical caps), so contact points lie on the
    rim edge rather than being offset by radius toward the ground.

    Algorithm:
    1. Compute cylinder axis in world frame
    2. Find the "rim direction" perpendicular to axis that points most downward
    3. Test bottom endpoint + rim offset (lowest point on bottom rim)

    Returns:
        Tuple of (dist, contact_x, contact_y, contact_z):
        - dist: Signed distance from cylinder surface to plane (negative = penetration).
        - contact: Contact point on the ground plane.
    """
    # Get cylinder axis in world frame (local Z)
    var axis = rotate_vector_by_quat(
        Scalar[DTYPE](0.0),
        Scalar[DTYPE](0.0),
        Scalar[DTYPE](1.0),
        cyl_qx,
        cyl_qy,
        cyl_qz,
        cyl_qw,
    )
    var ax = axis[0]
    var ay = axis[1]
    var az = axis[2]

    # Plane normal is (0, 0, 1). Find the rim direction that points most downward.
    # The rim vector is perpendicular to the cylinder axis and in the plane containing
    # the axis and the ground normal. rim = normalize(n - (n·axis)*axis) where n = (0,0,1)
    # Then the lowest point is: endpoint - rim * radius (toward ground)

    # n_dot_axis = az (since n = (0,0,1))
    var n_dot_axis = az

    # rim = (0,0,1) - az * axis = (-az*ax, -az*ay, 1 - az*az)
    var rim_x = -n_dot_axis * ax
    var rim_y = -n_dot_axis * ay
    var rim_z = Scalar[DTYPE](1.0) - n_dot_axis * n_dot_axis
    var rim_len = sqrt(rim_x * rim_x + rim_y * rim_y + rim_z * rim_z)

    if rim_len > Scalar[DTYPE](1e-10):
        var inv_len = Scalar[DTYPE](1.0) / rim_len
        rim_x *= inv_len
        rim_y *= inv_len
        rim_z *= inv_len
    else:
        # Cylinder axis is vertical — any horizontal rim direction works
        rim_x = Scalar[DTYPE](1.0)
        rim_y = Scalar[DTYPE](0.0)
        rim_z = Scalar[DTYPE](0.0)

    # Flip cylinder axis so it points toward the ground (lower endpoint first)
    var flip_ax = ax
    var flip_ay = ay
    var flip_az = az
    if az > Scalar[DTYPE](0.0):
        flip_ax = -ax
        flip_ay = -ay
        flip_az = -az

    # Bottom endpoint (in direction of flipped axis)
    var ep_x = cyl_x + flip_ax * half_length
    var ep_y = cyl_y + flip_ay * half_length
    var ep_z = cyl_z + flip_az * half_length

    # Lowest point on bottom rim: endpoint - rim * radius (rim points UP away from ground)
    var low_x = ep_x - rim_x * radius
    var low_y = ep_y - rim_y * radius
    var low_z = ep_z - rim_z * radius

    # Distance from lowest point to ground (no radius offset — flat end)
    var dist = low_z - ground_z

    # Contact point on the ground plane
    var contact_x = low_x
    var contact_y = low_y
    var contact_z = ground_z

    return (dist, contact_x, contact_y, contact_z)


@always_inline
def cylinder_sphere[
    DTYPE: DType
](
    # Cylinder
    cyl_x: Scalar[DTYPE],
    cyl_y: Scalar[DTYPE],
    cyl_z: Scalar[DTYPE],
    cyl_qx: Scalar[DTYPE],
    cyl_qy: Scalar[DTYPE],
    cyl_qz: Scalar[DTYPE],
    cyl_qw: Scalar[DTYPE],
    cyl_half_len: Scalar[DTYPE],
    cyl_radius: Scalar[DTYPE],
    # Sphere
    sph_x: Scalar[DTYPE],
    sph_y: Scalar[DTYPE],
    sph_z: Scalar[DTYPE],
    sph_radius: Scalar[DTYPE],
) -> Tuple[
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
]:
    """Cylinder-sphere collision detection (matching MuJoCo mjc_SphereCylinder).

    Three cases based on where the sphere center projects onto the cylinder:
    1. SIDE: Sphere is beside the cylinder body → sphere-line distance
    2. CAP: Sphere is above/below a flat end-cap → plane-sphere distance
    3. CORNER: Sphere is near the rim edge → sphere-point distance

    Args:
        cyl_x: Cylinder center x.
        cyl_y: Cylinder center y.
        cyl_z: Cylinder center z.
        cyl_qx: Cylinder orientation x.
        cyl_qy: Cylinder orientation y.
        cyl_qz: Cylinder orientation z.
        cyl_qw: Cylinder orientation w.
        cyl_half_len: Cylinder half-length.
        cyl_radius: Cylinder radius.
        sph_x: Sphere center x.
        sph_y: Sphere center y.
        sph_z: Sphere center z.
        sph_radius: Sphere radius.

    Returns:
        Tuple of (dist, contact_x, contact_y, contact_z, normal_x, normal_y, normal_z).
    """
    # Get cylinder axis in world frame
    var axis = rotate_vector_by_quat(
        Scalar[DTYPE](0.0),
        Scalar[DTYPE](0.0),
        Scalar[DTYPE](1.0),
        cyl_qx,
        cyl_qy,
        cyl_qz,
        cyl_qw,
    )
    var ax = axis[0]
    var ay = axis[1]
    var az = axis[2]

    # Vector from cylinder center to sphere center
    var dx = sph_x - cyl_x
    var dy = sph_y - cyl_y
    var dz = sph_z - cyl_z

    # Project onto cylinder axis: t = dot(d, axis)
    var t = dx * ax + dy * ay + dz * az

    # Radial vector (perpendicular to axis)
    var rad_x = dx - t * ax
    var rad_y = dy - t * ay
    var rad_z = dz - t * az
    var rad_dist = sqrt(rad_x * rad_x + rad_y * rad_y + rad_z * rad_z)

    # Determine case
    var t_clamped = t
    if t_clamped < -cyl_half_len:
        t_clamped = -cyl_half_len
    elif t_clamped > cyl_half_len:
        t_clamped = cyl_half_len

    var on_side = t >= -cyl_half_len and t <= cyl_half_len
    var inside_radius = rad_dist <= cyl_radius

    var dist: Scalar[DTYPE]
    var cx: Scalar[DTYPE]
    var cy: Scalar[DTYPE]
    var cz: Scalar[DTYPE]
    var nx: Scalar[DTYPE]
    var ny: Scalar[DTYPE]
    var nz: Scalar[DTYPE]

    if on_side and not inside_radius:
        # SIDE case: closest point is on the cylinder side surface
        # Normalize radial direction
        var inv_rad = Scalar[DTYPE](1.0) / rad_dist
        var nr_x = rad_x * inv_rad
        var nr_y = rad_y * inv_rad
        var nr_z = rad_z * inv_rad

        # Closest point on cylinder surface
        var surf_x = cyl_x + t * ax + cyl_radius * nr_x
        var surf_y = cyl_y + t * ay + cyl_radius * nr_y
        var surf_z = cyl_z + t * az + cyl_radius * nr_z

        dist = rad_dist - cyl_radius - sph_radius
        nx = nr_x
        ny = nr_y
        nz = nr_z

        # Contact = midpoint between surfaces
        var half_d = Scalar[DTYPE](0.5) * dist
        cx = surf_x + nx * half_d
        cy = surf_y + ny * half_d
        cz = surf_z + nz * half_d

    elif not on_side and inside_radius:
        # CAP case: sphere is above/below a flat end-cap
        # Normal points along axis direction (toward sphere)
        if t > Scalar[DTYPE](0.0):
            nx = ax
            ny = ay
            nz = az
            dist = (t - cyl_half_len) - sph_radius
        else:
            nx = -ax
            ny = -ay
            nz = -az
            dist = (-t - cyl_half_len) - sph_radius

        # Closest point on cap surface
        var cap_x = cyl_x + t_clamped * ax + rad_x
        var cap_y = cyl_y + t_clamped * ay + rad_y
        var cap_z = cyl_z + t_clamped * az + rad_z

        var half_d = Scalar[DTYPE](0.5) * dist
        cx = cap_x + nx * half_d
        cy = cap_y + ny * half_d
        cz = cap_z + nz * half_d

    else:
        # CORNER case (or degenerate): closest point is on the rim edge
        # Find the closest point on the rim circle
        var rim_x: Scalar[DTYPE]
        var rim_y: Scalar[DTYPE]
        var rim_z: Scalar[DTYPE]

        if rad_dist > Scalar[DTYPE](1e-10):
            var inv_rad = Scalar[DTYPE](1.0) / rad_dist
            rim_x = cyl_x + t_clamped * ax + cyl_radius * rad_x * inv_rad
            rim_y = cyl_y + t_clamped * ay + cyl_radius * rad_y * inv_rad
            rim_z = cyl_z + t_clamped * az + cyl_radius * rad_z * inv_rad
        else:
            # Sphere is on the axis — pick arbitrary radial direction
            # Use the X axis of the cylinder's local frame
            var local_x = rotate_vector_by_quat(
                Scalar[DTYPE](1.0),
                Scalar[DTYPE](0.0),
                Scalar[DTYPE](0.0),
                cyl_qx,
                cyl_qy,
                cyl_qz,
                cyl_qw,
            )
            rim_x = cyl_x + t_clamped * ax + cyl_radius * local_x[0]
            rim_y = cyl_y + t_clamped * ay + cyl_radius * local_x[1]
            rim_z = cyl_z + t_clamped * az + cyl_radius * local_x[2]

        # Sphere-point distance
        var to_sph_x = sph_x - rim_x
        var to_sph_y = sph_y - rim_y
        var to_sph_z = sph_z - rim_z
        var to_sph_dist = sqrt(
            to_sph_x * to_sph_x + to_sph_y * to_sph_y + to_sph_z * to_sph_z
        )

        if to_sph_dist > Scalar[DTYPE](1e-10):
            var inv_d = Scalar[DTYPE](1.0) / to_sph_dist
            nx = to_sph_x * inv_d
            ny = to_sph_y * inv_d
            nz = to_sph_z * inv_d
        else:
            nx = Scalar[DTYPE](0.0)
            ny = Scalar[DTYPE](0.0)
            nz = Scalar[DTYPE](1.0)

        dist = to_sph_dist - sph_radius

        var half_d = Scalar[DTYPE](0.5) * dist
        cx = rim_x + nx * half_d
        cy = rim_y + ny * half_d
        cz = rim_z + nz * half_d

    return (dist, cx, cy, cz, nx, ny, nz)


# =============================================================================
# Box Collision Primitives (Phase 9)
# =============================================================================


@always_inline
def _check_vertex[
    DTYPE: DType
](
    box_x: Scalar[DTYPE],
    box_y: Scalar[DTYPE],
    box_z: Scalar[DTYPE],
    box_qx: Scalar[DTYPE],
    box_qy: Scalar[DTYPE],
    box_qz: Scalar[DTYPE],
    box_qw: Scalar[DTYPE],
    half_x: Scalar[DTYPE],
    half_y: Scalar[DTYPE],
    half_z: Scalar[DTYPE],
    sx: Scalar[DTYPE],
    sy: Scalar[DTYPE],
    sz: Scalar[DTYPE],
    mut min_z: Scalar[DTYPE],
    mut lowest_x: Scalar[DTYPE],
    mut lowest_y: Scalar[DTYPE],
):
    """Check one vertex and update minimum if lower."""
    var lx = sx * half_x
    var ly = sy * half_y
    var lz = sz * half_z
    var rotated = rotate_vector_by_quat(
        lx, ly, lz, box_qx, box_qy, box_qz, box_qw
    )
    var vx = box_x + rotated[0]
    var vy = box_y + rotated[1]
    var vz = box_z + rotated[2]
    if vz < min_z:
        min_z = vz
        lowest_x = vx
        lowest_y = vy


@always_inline
def box_plane[
    DTYPE: DType
](
    # Box center and orientation
    box_x: Scalar[DTYPE],
    box_y: Scalar[DTYPE],
    box_z: Scalar[DTYPE],
    box_qx: Scalar[DTYPE],
    box_qy: Scalar[DTYPE],
    box_qz: Scalar[DTYPE],
    box_qw: Scalar[DTYPE],
    half_x: Scalar[DTYPE],
    half_y: Scalar[DTYPE],
    half_z: Scalar[DTYPE],
    # Plane (horizontal at ground_z)
    ground_z: Scalar[DTYPE],
) -> Tuple[Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE]]:
    """Box-plane collision detection (ground plane with normal = +Z).

    A box is defined by its half-extents along each local axis.

    Algorithm:
    1. Compute all 8 vertices of the box in world frame
    2. Find the lowest vertex (minimum z)
    3. Compute signed distance from lowest vertex to plane

    Returns:
        Tuple of (dist, contact_x, contact_y, contact_z):
        - dist: Signed distance from box surface to plane (negative = penetration).
        - contact: Contact point on the ground plane below lowest vertex.
    """
    # Compute all 8 box vertices in world frame
    # Local vertex offsets: (+/-hx, +/-hy, +/-hz)
    var min_z = box_z + Scalar[DTYPE](1e10)  # Start with large value
    var lowest_x = box_x
    var lowest_y = box_y

    # Check all 8 corners explicitly (GPU-compatible, no heap allocation)
    var NEG = Scalar[DTYPE](-1.0)
    var POS = Scalar[DTYPE](1.0)

    _check_vertex(
        box_x,
        box_y,
        box_z,
        box_qx,
        box_qy,
        box_qz,
        box_qw,
        half_x,
        half_y,
        half_z,
        NEG,
        NEG,
        NEG,
        min_z,
        lowest_x,
        lowest_y,
    )
    _check_vertex(
        box_x,
        box_y,
        box_z,
        box_qx,
        box_qy,
        box_qz,
        box_qw,
        half_x,
        half_y,
        half_z,
        NEG,
        NEG,
        POS,
        min_z,
        lowest_x,
        lowest_y,
    )
    _check_vertex(
        box_x,
        box_y,
        box_z,
        box_qx,
        box_qy,
        box_qz,
        box_qw,
        half_x,
        half_y,
        half_z,
        NEG,
        POS,
        NEG,
        min_z,
        lowest_x,
        lowest_y,
    )
    _check_vertex(
        box_x,
        box_y,
        box_z,
        box_qx,
        box_qy,
        box_qz,
        box_qw,
        half_x,
        half_y,
        half_z,
        NEG,
        POS,
        POS,
        min_z,
        lowest_x,
        lowest_y,
    )
    _check_vertex(
        box_x,
        box_y,
        box_z,
        box_qx,
        box_qy,
        box_qz,
        box_qw,
        half_x,
        half_y,
        half_z,
        POS,
        NEG,
        NEG,
        min_z,
        lowest_x,
        lowest_y,
    )
    _check_vertex(
        box_x,
        box_y,
        box_z,
        box_qx,
        box_qy,
        box_qz,
        box_qw,
        half_x,
        half_y,
        half_z,
        POS,
        NEG,
        POS,
        min_z,
        lowest_x,
        lowest_y,
    )
    _check_vertex(
        box_x,
        box_y,
        box_z,
        box_qx,
        box_qy,
        box_qz,
        box_qw,
        half_x,
        half_y,
        half_z,
        POS,
        POS,
        NEG,
        min_z,
        lowest_x,
        lowest_y,
    )
    _check_vertex(
        box_x,
        box_y,
        box_z,
        box_qx,
        box_qy,
        box_qz,
        box_qw,
        half_x,
        half_y,
        half_z,
        POS,
        POS,
        POS,
        min_z,
        lowest_x,
        lowest_y,
    )

    # Signed distance from lowest vertex to ground
    var dist = min_z - ground_z

    # Contact point is on ground below lowest vertex
    var contact_x = lowest_x
    var contact_y = lowest_y
    var contact_z = ground_z

    return (dist, contact_x, contact_y, contact_z)


@always_inline
def box_sphere[
    DTYPE: DType
](
    # Box
    box_x: Scalar[DTYPE],
    box_y: Scalar[DTYPE],
    box_z: Scalar[DTYPE],
    box_qx: Scalar[DTYPE],
    box_qy: Scalar[DTYPE],
    box_qz: Scalar[DTYPE],
    box_qw: Scalar[DTYPE],
    half_x: Scalar[DTYPE],
    half_y: Scalar[DTYPE],
    half_z: Scalar[DTYPE],
    # Sphere
    sph_x: Scalar[DTYPE],
    sph_y: Scalar[DTYPE],
    sph_z: Scalar[DTYPE],
    sph_radius: Scalar[DTYPE],
) -> Tuple[
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
]:
    """Box-sphere collision detection.

    Algorithm:
    1. Transform sphere center to box's local frame
    2. Clamp sphere center to box bounds to find closest point on box
    3. Compute distance from clamped point to sphere center
    4. Transform result back to world frame

    Returns:
        Tuple of (dist, contact_x, contact_y, contact_z, normal_x, normal_y, normal_z):
        - dist: Signed distance (negative = penetration).
        - contact: Contact point (midpoint between surfaces).
        - normal: Unit vector pointing from box to sphere.
    """
    # Transform sphere center to box's local frame
    var rel_x = sph_x - box_x
    var rel_y = sph_y - box_y
    var rel_z = sph_z - box_z

    var local = rotate_vector_by_quat_inverse(
        rel_x, rel_y, rel_z, box_qx, box_qy, box_qz, box_qw
    )
    var local_x = local[0]
    var local_y = local[1]
    var local_z = local[2]

    # Clamp to box bounds (closest point on box surface in local frame)
    var clamp_x = local_x
    var clamp_y = local_y
    var clamp_z = local_z

    if clamp_x < -half_x:
        clamp_x = -half_x
    elif clamp_x > half_x:
        clamp_x = half_x

    if clamp_y < -half_y:
        clamp_y = -half_y
    elif clamp_y > half_y:
        clamp_y = half_y

    if clamp_z < -half_z:
        clamp_z = -half_z
    elif clamp_z > half_z:
        clamp_z = half_z

    # Vector from closest point to sphere center (in local frame)
    var dx = local_x - clamp_x
    var dy = local_y - clamp_y
    var dz = local_z - clamp_z
    var dist_sq = dx * dx + dy * dy + dz * dz
    var dist_to_center = sqrt(dist_sq)

    # Signed distance (surface to surface)
    var dist = dist_to_center - sph_radius

    # Compute normal (from box to sphere)
    var nx_local: Scalar[DTYPE]
    var ny_local: Scalar[DTYPE]
    var nz_local: Scalar[DTYPE]

    # ⚠ THE INTERIOR CASE NEEDS ITS OWN CONTACT POINT, not `dist/2` along the
    # normal. `clamp_*` equals the sphere CENTRE once the centre is inside the
    # box, so the exterior formula measures from the wrong origin and lands
    # `face_gap` away from MuJoCo's point. Depth and normal stay correct, which
    # is why a gate comparing only those two passes — see
    # `tests/physics3d/test_capsule_box_sweep.mojo`, which did exactly that and
    # missed this until stacker's held cube showed a 15% qacc error with every
    # depth and normal matching.
    var interior = False
    var face_gap = Scalar[DTYPE](0)

    if dist_to_center > Scalar[DTYPE](1e-10):
        var inv_dist = Scalar[DTYPE](1.0) / dist_to_center
        nx_local = dx * inv_dist
        ny_local = dy * inv_dist
        nz_local = dz * inv_dist
    else:
        # Sphere center is inside or on box surface
        # Find which face is closest and use its normal
        var face_dist_x = half_x - abs(local_x)
        var face_dist_y = half_y - abs(local_y)
        var face_dist_z = half_z - abs(local_z)

        if face_dist_x <= face_dist_y and face_dist_x <= face_dist_z:
            # X face is closest
            nx_local = Scalar[DTYPE](1.0) if local_x >= Scalar[DTYPE](
                0
            ) else Scalar[DTYPE](-1.0)
            ny_local = Scalar[DTYPE](0.0)
            nz_local = Scalar[DTYPE](0.0)
            dist = -face_dist_x - sph_radius
            interior = True
            face_gap = face_dist_x
        elif face_dist_y <= face_dist_z:
            # Y face is closest
            nx_local = Scalar[DTYPE](0.0)
            ny_local = Scalar[DTYPE](1.0) if local_y >= Scalar[DTYPE](
                0
            ) else Scalar[DTYPE](-1.0)
            nz_local = Scalar[DTYPE](0.0)
            dist = -face_dist_y - sph_radius
            interior = True
            face_gap = face_dist_y
        else:
            # Z face is closest
            nx_local = Scalar[DTYPE](0.0)
            ny_local = Scalar[DTYPE](0.0)
            nz_local = Scalar[DTYPE](1.0) if local_z >= Scalar[DTYPE](
                0
            ) else Scalar[DTYPE](-1.0)
            dist = -face_dist_z - sph_radius
            interior = True
            face_gap = face_dist_z

    # Transform normal back to world frame
    var normal_world = rotate_vector_by_quat(
        nx_local, ny_local, nz_local, box_qx, box_qy, box_qz, box_qw
    )
    var nx = normal_world[0]
    var ny = normal_world[1]
    var nz = normal_world[2]

    # Transform closest point on box to world frame
    var closest_world = rotate_vector_by_quat(
        clamp_x, clamp_y, clamp_z, box_qx, box_qy, box_qz, box_qw
    )
    var closest_x = box_x + closest_world[0]
    var closest_y = box_y + closest_world[1]
    var closest_z = box_z + closest_world[2]

    # Contact point is midpoint between surfaces.
    #   exterior  `closest` is on the box surface, so mid = closest + n*dist/2,
    #             which is `mjraw_SphereBox`'s 0.5*(clamped + deepest)
    #   interior  `closest` IS the sphere centre, and MuJoCo's is
    #             centre + nearest*(radius - face_gap)/2
    #
    # ⚠ `nearest` IS THE NEGATION OF OUR NORMAL. MuJoCo's interior normal points
    # from the nearest face INTO the box (its convention is geom1 -> geom2, i.e.
    # sphere -> box); ours points out of the box toward the sphere. So the
    # offset along OUR normal is (face_gap - radius)/2, and writing MuJoCo's
    # expression verbatim moves the point the wrong way by `face_gap` — the same
    # distance the original `dist/2` was wrong by, in the opposite direction.
    var half_dist = Scalar[DTYPE](0.5) * dist
    if interior:
        half_dist = Scalar[DTYPE](0.5) * (face_gap - sph_radius)
    var contact_x = closest_x + nx * half_dist
    var contact_y = closest_y + ny * half_dist
    var contact_z = closest_z + nz * half_dist

    return (dist, contact_x, contact_y, contact_z, nx, ny, nz)


@always_inline
def _capsule_box_best_segment_pos[
    DTYPE: DType
](
    pos_x: Scalar[DTYPE],
    pos_y: Scalar[DTYPE],
    pos_z: Scalar[DTYPE],
    hax_x: Scalar[DTYPE],
    hax_y: Scalar[DTYPE],
    hax_z: Scalar[DTYPE],
    sx: Scalar[DTYPE],
    sy: Scalar[DTYPE],
    sz: Scalar[DTYPE],
    cap_radius: Scalar[DTYPE],
    margin: Scalar[DTYPE],
    mut cltype: Int,
    mut clface: Int,
    mut clcorner: Int,
    mut cledge: Int,
    mut bestboxpos: Scalar[DTYPE],
) -> Scalar[DTYPE]:
    """Where on a capsule's axis it comes closest to a box's SURFACE.

    Everything is in the BOX'S LOCAL FRAME: the box is centred at the origin
    with half-extents `(sx, sy, sz)`, and the capsule's axis segment is
    `pos + halfaxis * s` for `s` in [-1, 1]. Returns that `s`.

    This is `mjraw_CapsuleBox`'s search (`engine_collision_box.c`), which the
    caller then reduces to box/sphere at the returned point exactly as MuJoCo
    reduces to `mjraw_SphereBox`. Two families of candidate:

      FACE  each ENDPOINT, clamped into the box. Accepted only when the
            endpoint is outside along at most ONE axis, which is what makes it
            a face (or interior) case rather than an edge or corner one — those
            are covered exactly by the edge family below, and letting a corner
            through here would return the distance to the corner while claiming
            a face.
      EDGE  all 12 box edges against the segment, as a segment/segment closest
            point with both parameters clamped to [-1, 1]. An edge's midpoint
            is a corner with the edge's own component zeroed, and it runs along
            that axis with half-length `size[j]` — hence the `i & (1 << j)`
            filter, which visits each edge once.

    ⚠ NOT the point closest to the box's CENTRE. That is what this replaced and
    the two agree only for face contacts; see task #45.

    ⚠ THE DEGENERATE EDGE IS SKIPPED, NOT CLAMPED. When the capsule axis is
    parallel to box axis `j`, `det` vanishes for that axis's four edges and
    they carry no information — the other eight still do. Clamping a vanishing
    determinant instead would return an arbitrary point on a parallel edge and
    win the comparison with a bogus distance.

    The `mut` outs are MuJoCo's classification of the winning candidate, which
    `_capsule_box_second_pos` needs to place the SECOND contact:

        cltype     -4 nothing found, -3/-1 an endpoint against a face,
                   0..8 an edge (`s1 * 3 + s2` of the two clamp states)
        clface     which box axis the winning endpoint was clamped on, -1 if
                   the endpoint is inside the box
        clcorner   which of the 8 corners the winning edge belongs to
        cledge     which axis the winning edge runs along
        bestboxpos where on that edge, in [-1, 1]
    """
    comptime MINVAL = Scalar[DTYPE](1e-15)

    cltype = -4
    clface = -1
    clcorner = 0
    cledge = 0
    bestboxpos = Scalar[DTYPE](0)

    var best = Scalar[DTYPE](0)
    # MuJoCo's `bestdistmax`, not an arbitrary large number: a candidate no
    # closer than this is not accepted at all, which is what leaves `cltype` at
    # -4 and means "no contact".
    var best_d2 = margin + Scalar[DTYPE](2) * (
        cap_radius
        + sqrt(hax_x * hax_x + hax_y * hax_y + hax_z * hax_z)
        + sx + sy + sz
    )
    # ⚠ SQUARED: every candidate below is a squared distance. MuJoCo 3.16
    # (`f9ae59541`); until then the bound was a length compared to squares,
    # which rejected a candidate farther than about 1 m with sizes near 0.25.
    best_d2 = best_d2 * best_d2
    var found = False

    # ── faces: the two endpoints ────────────────────────────────────────────
    var ends = [Scalar[DTYPE](-1), Scalar[DTYPE](1)]
    for k in range(2):
        var i = ends[k]
        var ex = pos_x + hax_x * i
        var ey = pos_y + hax_y * i
        var ez = pos_z + hax_z * i

        var cx = ex
        var cy = ey
        var cz = ez
        var nclamp = 0
        var caxis = -1
        if cx < -sx:
            cx = -sx
            nclamp += 1
            caxis = 0
        elif cx > sx:
            cx = sx
            nclamp += 1
            caxis = 0
        if cy < -sy:
            cy = -sy
            nclamp += 1
            caxis = 1
        elif cy > sy:
            cy = sy
            nclamp += 1
            caxis = 1
        if cz < -sz:
            cz = -sz
            nclamp += 1
            caxis = 2
        elif cz > sz:
            cz = sz
            nclamp += 1
            caxis = 2
        if nclamp > 1:
            continue

        var dx = cx - ex
        var dy = cy - ey
        var dz = cz - ez
        var d2 = dx * dx + dy * dy + dz * dz
        if d2 < best_d2:
            best_d2 = d2
            best = i
            found = True
            cltype = -2 + Int(i)
            clface = caxis

    # ── edges: all 12, as segment vs segment ────────────────────────────────
    var sizes = [sx, sy, sz]
    var hax = [hax_x, hax_y, hax_z]
    var pos = [pos_x, pos_y, pos_z]
    for j in range(3):
        var sj = sizes[j]
        for i in range(8):
            if (i & (1 << j)) != 0:
                continue
            # The edge's midpoint: a corner with component j zeroed.
            var e0 = sx if (i & 1) != 0 else -sx
            var e1 = sy if (i & 2) != 0 else -sy
            var e2 = sz if (i & 4) != 0 else -sz
            var edge = [e0, e1, e2]
            edge[j] = Scalar[DTYPE](0)

            var dif0 = edge[0] - pos[0]
            var dif1 = edge[1] - pos[1]
            var dif2 = edge[2] - pos[2]

            var ma = sj * sj
            var mb = -sj * hax[j]
            var mc = hax_x * hax_x + hax_y * hax_y + hax_z * hax_z

            var difs = [dif0, dif1, dif2]
            var u = -sj * difs[j]
            var v = hax_x * dif0 + hax_y * dif1 + hax_z * dif2

            var det = ma * mc - mb * mb
            if abs(det) < MINVAL:
                continue
            var idet = Scalar[DTYPE](1) / det

            var x1 = (mc * u - mb * v) * idet
            var x2 = (ma * v - mb * u) * idet
            # `s1`/`s2` record WHICH END each parameter clamped to (0 low, 1
            # unclamped, 2 high). MuJoCo packs them as `s1 * 3 + s2` into
            # `cltype`, and the second-point logic reads that back to tell a
            # corner contact from a mid-edge one.
            var s1 = 1
            var s2 = 1

            if x1 > Scalar[DTYPE](1):
                x1 = Scalar[DTYPE](1)
                s1 = 2
                x2 = (v - mb) / mc
            elif x1 < Scalar[DTYPE](-1):
                x1 = Scalar[DTYPE](-1)
                s1 = 0
                x2 = (v + mb) / mc

            if x2 > Scalar[DTYPE](1):
                x2 = Scalar[DTYPE](1)
                s2 = 2
                x1 = (u - mb) / ma
                if x1 > Scalar[DTYPE](1):
                    x1 = Scalar[DTYPE](1)
                    s1 = 2
                elif x1 < Scalar[DTYPE](-1):
                    x1 = Scalar[DTYPE](-1)
                    s1 = 0
            elif x2 < Scalar[DTYPE](-1):
                x2 = Scalar[DTYPE](-1)
                s2 = 0
                x1 = (u + mb) / ma
                if x1 > Scalar[DTYPE](1):
                    x1 = Scalar[DTYPE](1)
                    s1 = 2
                elif x1 < Scalar[DTYPE](-1):
                    x1 = Scalar[DTYPE](-1)
                    s1 = 0

            # Vector from the point on the capsule to the point on the edge.
            var g0 = dif0 - hax_x * x2
            var g1 = dif1 - hax_y * x2
            var g2 = dif2 - hax_z * x2
            var gg = [g0, g1, g2]
            gg[j] = gg[j] + sj * x1
            var d2 = gg[0] * gg[0] + gg[1] * gg[1] + gg[2] * gg[2]

            # The `- MINVAL` is MuJoCo's, and it matters: it stops a tie broken
            # by round-off from moving the contact point between two edges that
            # are exactly equidistant, which a numerically-parallel axis makes
            # common.
            if d2 < best_d2 - MINVAL:
                best_d2 = d2
                best = x2
                found = True
                bestboxpos = x1
                var pk = s1 * 3 + s2
                clcorner = i + (1 << j) * (pk // 6)
                cledge = j
                cltype = pk

    if not found:
        return Scalar[DTYPE](0)
    return best


# A capsule against a box gets at most two contacts: MuJoCo calls
# `mjraw_SphereBox` once at `bestsegmentpos` and, when the geometry supports it,
# once more at `bestsegmentpos + secondpos`.
comptime CB_MAX_POINTS: Int = 2

# `secondpos` is initialised out of range to mean "no second point"; MuJoCo
# tests `secondpos > -3` afterwards.
comptime _CB_NO_SECOND: Float64 = -4.0


@always_inline
def _sel3[
    DTYPE: DType
](i: Int, a: Scalar[DTYPE], b: Scalar[DTYPE], c: Scalar[DTYPE]) -> Scalar[
    DTYPE
]:
    """Pick component `i` of a 3-vector held in three SCALARS.

    ⚠⚠ THIS EXISTS BECAUSE A PER-THREAD ARRAY MISCOMPUTES ON METAL — defect
    27. `_capsule_box_second_pos` held `s`/`hax`/`pos`/`axis` as
    `Array[Scalar, 3]` and indexed them by a runtime axis. Measured from
    the LIVE GPU detection run, with the parameter and the array element
    smuggled out side by side through the contact record:

        hax_y (param)   CPU 0.059999994933605194   GPU 0.059999994933605194
        hax[1] (array)  CPU 0.059999994933605194   GPU -0.0

    The value arrives correctly and reads back as -0.0 from the array. That
    made `e1 = 2*s/|hax|` a nan, so BOTH `if e1 < secondpos` clamps silently
    failed and `secondpos` kept its initial `1 - bestsegmentpos` — a 0.27 swing
    in a unit normal on the second manifold point, which is defect 27 entire.

    Same class as the RK4 elliptic OOM and the 16-wide wrap arrays in
    `_tendon_env`, whose comment already prescribes the cure: read components
    INLINE and never buffer them. WRONG NUMBERS, not a crash.
    """
    if i == 0:
        return a
    if i == 1:
        return b
    return c


@always_inline
def _capsule_box_second_pos[
    DTYPE: DType
](
    pos_x: Scalar[DTYPE],
    pos_y: Scalar[DTYPE],
    pos_z: Scalar[DTYPE],
    hax_x: Scalar[DTYPE],
    hax_y: Scalar[DTYPE],
    hax_z: Scalar[DTYPE],
    sx: Scalar[DTYPE],
    sy: Scalar[DTYPE],
    sz: Scalar[DTYPE],
    bestsegmentpos: Scalar[DTYPE],
    bestboxpos: Scalar[DTYPE],
    cltype: Int,
    clface: Int,
    clcorner: Int,
    cledge: Int,
) -> Scalar[DTYPE]:
    """How far along the capsule axis MuJoCo puts its SECOND contact.

    Returns an offset from `bestsegmentpos`, or `_CB_NO_SECOND` when the
    geometry admits only one point. Port of the `cltype` dispatch in
    `mjraw_CapsuleBox` (`engine_collision_box.c`, lines 400-568).

    A capsule lying along a box FACE touches over a whole segment, and one
    point cannot express that: it leaves the capsule free to pivot about the
    single contact, exactly the failure a box on one contact point has. Which
    of the three branches applies is decided by what the FIRST point was
    closest to — a corner, an edge, or a face — and the answer is always
    "walk along the capsule until it leaves the box, then clamp".
    """
    # NO PER-THREAD ARRAYS HERE — see `_sel3`. Components are selected inline
    # from scalars; on Metal a 3-element per-thread array indexed by a runtime
    # axis reads back garbage (defect 27).

    # `axisdir` is the octant the capsule's half-axis points into; XORing it
    # with `clcorner` is MuJoCo's trick for the RELATIVE orientation of the
    # capsule and the closest corner.
    var axisdir = 0
    if hax_x > Scalar[DTYPE](0):
        axisdir += 1
    if hax_y > Scalar[DTYPE](0):
        axisdir += 2
    if hax_z > Scalar[DTYPE](0):
        axisdir += 4

    var hlen = sqrt(hax_x * hax_x + hax_y * hax_y + hax_z * hax_z)
    if hlen <= Scalar[DTYPE](0):
        return Scalar[DTYPE](_CB_NO_SECOND)
    # MuJoCo's `axis` is the UNIT capsule direction; `halfaxis` is that scaled
    # by the half-length. Only `axis` is compared against 0.5 below.
    var axis_x = hax_x / hlen
    var axis_y = hax_y / hlen
    var axis_z = hax_z / hlen

    var secondpos = Scalar[DTYPE](_CB_NO_SECOND)

    if cltype >= 0 and (cltype // 3) != 1:
        # The first point is at a CORNER of the box.
        var c1 = axisdir ^ clcorner
        # Pointing straight at or straight away from the corner: nothing else
        # can touch.
        if c1 == 0 or c1 == 7:
            return Scalar[DTYPE](_CB_NO_SECOND)

        var mul: Scalar[DTYPE]
        var de: Scalar[DTYPE]
        var dp: Scalar[DTYPE]
        if c1 == 1 or c1 == 2 or c1 == 4:
            mul = Scalar[DTYPE](1)
            de = Scalar[DTYPE](1) - bestsegmentpos
            dp = Scalar[DTYPE](1) + bestsegmentpos
        else:
            mul = Scalar[DTYPE](-1)
            c1 = 7 - c1
            dp = Scalar[DTYPE](1) - bestsegmentpos
            de = Scalar[DTYPE](1) + bestsegmentpos

        var ax = 0
        var ax1 = 1
        var ax2 = 2
        if c1 == 2:
            ax = 1
            ax1 = 2
            ax2 = 0
        elif c1 == 4:
            ax = 2
            ax1 = 0
            ax2 = 1

        if _sel3[DTYPE](ax, axis_x, axis_y, axis_z) * _sel3[DTYPE](ax, axis_x, axis_y, axis_z) > Scalar[DTYPE](0.5):
            # Second point along the box EDGE the capsule runs down.
            secondpos = de
            var e1 = Scalar[DTYPE](2) * _sel3[DTYPE](ax, sx, sy, sz) / abs(_sel3[DTYPE](ax, hax_x, hax_y, hax_z))
            if e1 < secondpos:
                secondpos = e1
            secondpos *= mul
        else:
            # Second point along a box FACE.
            secondpos = dp
            var e1 = Scalar[DTYPE](2) * _sel3[DTYPE](ax1, sx, sy, sz) / abs(_sel3[DTYPE](ax1, hax_x, hax_y, hax_z))
            if e1 < secondpos:
                secondpos = e1
            e1 = Scalar[DTYPE](2) * _sel3[DTYPE](ax2, sx, sy, sz) / abs(_sel3[DTYPE](ax2, hax_x, hax_y, hax_z))
            if e1 < secondpos:
                secondpos = e1
            secondpos *= -mul

    elif cltype >= 0:
        # The first point is on the MIDDLE of a box edge.
        var c1 = axisdir ^ clcorner
        c1 &= 7 - (1 << cledge)
        # A T configuration (capsule crossing the edge) has no second contact;
        # only an X configuration does.
        if c1 != 1 and c1 != 2 and c1 != 4:
            return Scalar[DTYPE](_CB_NO_SECOND)

        var ax = cledge
        var ax1 = 1
        var ax2 = 2
        if cledge == 1:
            ax1 = 2
            ax2 = 0
        elif cledge == 2:
            ax1 = 0
            ax2 = 1

        # Whichever of the two adjacent faces the capsule lies flatter against.
        if abs(_sel3[DTYPE](ax1, axis_x, axis_y, axis_z)) > abs(_sel3[DTYPE](ax2, axis_x, axis_y, axis_z)):
            ax1 = ax2
        ax2 = 3 - ax - ax1

        var mul: Scalar[DTYPE]
        if (c1 & (1 << ax2)) != 0:
            mul = Scalar[DTYPE](1)
            secondpos = Scalar[DTYPE](1) - bestsegmentpos
        else:
            mul = Scalar[DTYPE](-1)
            secondpos = Scalar[DTYPE](1) + bestsegmentpos

        var e1 = Scalar[DTYPE](2) * _sel3[DTYPE](ax2, sx, sy, sz) / abs(_sel3[DTYPE](ax2, hax_x, hax_y, hax_z))
        if e1 < secondpos:
            secondpos = e1

        var e2 = Scalar[DTYPE](1) + bestboxpos
        if ((axisdir & (1 << ax)) != 0) == ((c1 & (1 << ax2)) != 0):
            e2 = Scalar[DTYPE](1) - bestboxpos

        e1 = _sel3[DTYPE](ax, sx, sy, sz) * e2 / abs(_sel3[DTYPE](ax, hax_x, hax_y, hax_z))
        if e1 < secondpos:
            secondpos = e1
        secondpos *= mul

    elif cltype < 0:
        # A capsule END is closest to a box FACE. Walk from the other end and
        # clamp at the first side plane it crosses.
        if clface == -1:
            # The closest point is INSIDE the box; there is no second point.
            return Scalar[DTYPE](_CB_NO_SECOND)
        var mul = Scalar[DTYPE](-1)
        if cltype == -3:
            mul = Scalar[DTYPE](1)

        secondpos = Scalar[DTYPE](2)
        var t_x = pos_x - hax_x * mul
        var t_y = pos_y - hax_y * mul
        var t_z = pos_z - hax_z * mul

        for i in range(3):
            if i == clface:
                continue
            var e1 = (_sel3[DTYPE](i, sx, sy, sz) - _sel3[DTYPE](i, t_x, t_y, t_z)) / _sel3[DTYPE](i, hax_x, hax_y, hax_z) * mul
            if e1 > Scalar[DTYPE](0) and e1 < secondpos:
                secondpos = e1
            e1 = (-_sel3[DTYPE](i, sx, sy, sz) - _sel3[DTYPE](i, t_x, t_y, t_z)) / _sel3[DTYPE](i, hax_x, hax_y, hax_z) * mul
            if e1 > Scalar[DTYPE](0) and e1 < secondpos:
                secondpos = e1
        secondpos *= mul

    return secondpos


@always_inline
def box_capsule[
    DTYPE: DType
](
    # Box
    box_x: Scalar[DTYPE],
    box_y: Scalar[DTYPE],
    box_z: Scalar[DTYPE],
    box_qx: Scalar[DTYPE],
    box_qy: Scalar[DTYPE],
    box_qz: Scalar[DTYPE],
    box_qw: Scalar[DTYPE],
    half_x: Scalar[DTYPE],
    half_y: Scalar[DTYPE],
    half_z: Scalar[DTYPE],
    # Capsule
    cap_x: Scalar[DTYPE],
    cap_y: Scalar[DTYPE],
    cap_z: Scalar[DTYPE],
    cap_qx: Scalar[DTYPE],
    cap_qy: Scalar[DTYPE],
    cap_qz: Scalar[DTYPE],
    cap_qw: Scalar[DTYPE],
    cap_half_len: Scalar[DTYPE],
    cap_radius: Scalar[DTYPE],
) -> Tuple[
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
]:
    """Box-capsule collision detection — the PRIMARY point only.

    Algorithm:
    1. Transform capsule endpoints to box's local frame
    2. Find closest point on capsule segment to box (clamped)
    3. Treat as box-sphere with the closest point as sphere center

    ⚠ THE NARROW PHASE NO LONGER CALLS THIS. `box_capsule_manifold` below emits
    the whole manifold (this point plus MuJoCo's second one) and is what
    `_capsule_box_contacts` uses. This stays because `cylinder_box` reduces a
    cylinder to a virtual capsule and wants a single point.

    Returns:
        Tuple of (dist, contact_x, contact_y, contact_z, normal_x, normal_y, normal_z):
        - dist: Signed distance (negative = penetration).
        - contact: Contact point (midpoint between surfaces).
        - normal: Unit vector pointing from box to capsule.
    """
    # Get capsule axis in world frame
    var cap_axis = rotate_vector_by_quat(
        Scalar[DTYPE](0.0),
        Scalar[DTYPE](0.0),
        Scalar[DTYPE](1.0),
        cap_qx,
        cap_qy,
        cap_qz,
        cap_qw,
    )
    var ax = cap_axis[0]
    var ay = cap_axis[1]
    var az = cap_axis[2]

    # Capsule endpoints in world frame
    var ep1_x = cap_x + ax * cap_half_len
    var ep1_y = cap_y + ay * cap_half_len
    var ep1_z = cap_z + az * cap_half_len
    var ep2_x = cap_x - ax * cap_half_len
    var ep2_y = cap_y - ay * cap_half_len
    var ep2_z = cap_z - az * cap_half_len

    # Transform capsule segment to box's local frame
    var rel1_x = ep1_x - box_x
    var rel1_y = ep1_y - box_y
    var rel1_z = ep1_z - box_z
    var local1 = rotate_vector_by_quat_inverse(
        rel1_x, rel1_y, rel1_z, box_qx, box_qy, box_qz, box_qw
    )

    var rel2_x = ep2_x - box_x
    var rel2_y = ep2_y - box_y
    var rel2_z = ep2_z - box_z
    var local2 = rotate_vector_by_quat_inverse(
        rel2_x, rel2_y, rel2_z, box_qx, box_qy, box_qz, box_qw
    )

    # The capsule as (centre, half-axis) in the box's local frame, which is the
    # parameterisation `_capsule_box_best_segment_pos` and MuJoCo both use:
    # the segment is `pos + halfaxis * s` for s in [-1, 1].
    var pos_x = (local1[0] + local2[0]) * Scalar[DTYPE](0.5)
    var pos_y = (local1[1] + local2[1]) * Scalar[DTYPE](0.5)
    var pos_z = (local1[2] + local2[2]) * Scalar[DTYPE](0.5)
    var hax_x = (local1[0] - local2[0]) * Scalar[DTYPE](0.5)
    var hax_y = (local1[1] - local2[1]) * Scalar[DTYPE](0.5)
    var hax_z = (local1[2] - local2[2]) * Scalar[DTYPE](0.5)

    # ⚠ THE POINT ON THE SEGMENT CLOSEST TO THE BOX'S SURFACE, NOT TO ITS
    # CENTRE. This used to project the box CENTRE onto the segment, which is a
    # different point whenever the box's nearest feature is not the face that
    # projection points at — i.e. for every edge and corner contact. It cost up
    # to 24 mm of depth and a fully reversed normal; see task #45 and
    # `tests/physics3d/test_capsule_box_sweep.mojo`.
    var cltype = -4
    var clface = -1
    var clcorner = 0
    var cledge = 0
    var bestboxpos = Scalar[DTYPE](0)
    var s = _capsule_box_best_segment_pos[DTYPE](
        pos_x, pos_y, pos_z, hax_x, hax_y, hax_z, half_x, half_y, half_z,
        cap_radius, Scalar[DTYPE](0),
        cltype, clface, clcorner, cledge, bestboxpos,
    )

    # Closest point on segment (in local frame)
    var closest_seg_x = pos_x + s * hax_x
    var closest_seg_y = pos_y + s * hax_y
    var closest_seg_z = pos_z + s * hax_z

    # Transform back to world frame for box-sphere test
    var closest_world = rotate_vector_by_quat(
        closest_seg_x,
        closest_seg_y,
        closest_seg_z,
        box_qx,
        box_qy,
        box_qz,
        box_qw,
    )
    var closest_x = box_x + closest_world[0]
    var closest_y = box_y + closest_world[1]
    var closest_z = box_z + closest_world[2]

    # Now treat as box-sphere collision
    return box_sphere(
        box_x,
        box_y,
        box_z,
        box_qx,
        box_qy,
        box_qz,
        box_qw,
        half_x,
        half_y,
        half_z,
        closest_x,
        closest_y,
        closest_z,
        cap_radius,
    )


@always_inline
def segment_box_depth[
    DTYPE: DType
](
    pos_x: Scalar[DTYPE], pos_y: Scalar[DTYPE], pos_z: Scalar[DTYPE],
    hax_x: Scalar[DTYPE], hax_y: Scalar[DTYPE], hax_z: Scalar[DTYPE],
    sx: Scalar[DTYPE], sy: Scalar[DTYPE], sz: Scalar[DTYPE],
    mut nx: Scalar[DTYPE], mut ny: Scalar[DTYPE], mut nz: Scalar[DTYPE],
    mut axis: Int,
) -> Scalar[DTYPE]:
    """How deep the segment `pos + hax * t`, |t| <= 1, is inside the box of
    half sizes `s` centred at the origin, not positive when they are apart;
    `n` is the shortest way out, and `axis` where it comes from: 0..2 the
    box's face axis, 3..5 the cross product of the box's axis `axis - 3` and
    the segment.

    MuJoCo's `segmentBoxDepth` (4.1, `026907613`): the separating axes of a
    box and a segment, the first of the least depth winning. An axis parallel
    to the segment has no cross product and is skipped. A segment of no
    length has the three face axes only.

    ⚠ SCALARS, NOT AN ARRAY OF THREE: `_sel3` says why (Metal).
    """
    comptime S = Scalar[DTYPE]
    comptime MINVAL = S(1e-15)
    var hl = sqrt(hax_x * hax_x + hax_y * hax_y + hax_z * hax_z)
    var inv = S(1) / hl if hl > MINVAL else S(0)
    var ux = hax_x * inv
    var uy = hax_y * inv
    var uz = hax_z * inv
    var depth = S(1e10)
    nx = S(0)
    ny = S(0)
    nz = S(0)
    axis = 0
    for k in range(6):
        var ex = S(1) if k % 3 == 0 else S(0)
        var ey = S(1) if k % 3 == 1 else S(0)
        var ez = S(1) if k % 3 == 2 else S(0)
        var cx = ex
        var cy = ey
        var cz = ez
        var usable = True
        if k >= 3:
            cx = ey * uz - ez * uy
            cy = ez * ux - ex * uz
            cz = ex * uy - ey * ux
            var norm = sqrt(cx * cx + cy * cy + cz * cz)
            usable = norm >= MINVAL
            var ninv = S(1) / norm if usable else S(0)
            cx *= ninv
            cy *= ninv
            cz *= ninv
        var cp = cx * pos_x + cy * pos_y + cz * pos_z
        var d = (
            abs(sx * cx) + abs(sy * cy) + abs(sz * cz)
            + hl * abs(cx * ux + cy * uy + cz * uz) - abs(cp)
        )
        if usable and d < depth:
            depth = d
            var sg = S(-1) if cp < S(0) else S(1)
            nx = cx * sg
            ny = cy * sg
            nz = cz * sg
            axis = k
    return depth


@always_inline
def box_capsule_manifold[
    DTYPE: DType
](
    # Box
    box_x: Scalar[DTYPE],
    box_y: Scalar[DTYPE],
    box_z: Scalar[DTYPE],
    box_qx: Scalar[DTYPE],
    box_qy: Scalar[DTYPE],
    box_qz: Scalar[DTYPE],
    box_qw: Scalar[DTYPE],
    half_x: Scalar[DTYPE],
    half_y: Scalar[DTYPE],
    half_z: Scalar[DTYPE],
    # Capsule
    cap_x: Scalar[DTYPE],
    cap_y: Scalar[DTYPE],
    cap_z: Scalar[DTYPE],
    cap_qx: Scalar[DTYPE],
    cap_qy: Scalar[DTYPE],
    cap_qz: Scalar[DTYPE],
    cap_qw: Scalar[DTYPE],
    cap_half_len: Scalar[DTYPE],
    cap_radius: Scalar[DTYPE],
    margin: Scalar[DTYPE],
    mut dist_out: Array[Scalar[DTYPE], CB_MAX_POINTS],
    mut pos_out: Array[Scalar[DTYPE], 3 * CB_MAX_POINTS],
    mut normal_out: Array[Scalar[DTYPE], 3 * CB_MAX_POINTS],
) -> Int:
    """Full contact MANIFOLD for a box/capsule pair — up to TWO points.

    Port of `mjraw_CapsuleBox`, as of MuJoCo 4.1. `box_capsule` above is this
    routine's first point on its own, and stays because `cylinder_box` reduces
    to it.

    ⚠ EACH POINT CARRIES ITS OWN NORMAL, unlike `box_box_manifold` where a face
    manifold shares one. MuJoCo runs `mjraw_SphereBox` independently at each
    segment position, and the two spheres can land on different box features —
    a capsule over an edge gets a face normal at one end and an edge normal at
    the other. Hence `normal_out` is 3 * CB_MAX_POINTS, not 3.

    Returns the number of points written. Normals point from the BOX to the
    CAPSULE, matching `box_capsule`.
    """
    var cap_axis = rotate_vector_by_quat(
        Scalar[DTYPE](0.0), Scalar[DTYPE](0.0), Scalar[DTYPE](1.0),
        cap_qx, cap_qy, cap_qz, cap_qw,
    )
    var ep1 = rotate_vector_by_quat_inverse(
        cap_x + cap_axis[0] * cap_half_len - box_x,
        cap_y + cap_axis[1] * cap_half_len - box_y,
        cap_z + cap_axis[2] * cap_half_len - box_z,
        box_qx, box_qy, box_qz, box_qw,
    )
    var ep2 = rotate_vector_by_quat_inverse(
        cap_x - cap_axis[0] * cap_half_len - box_x,
        cap_y - cap_axis[1] * cap_half_len - box_y,
        cap_z - cap_axis[2] * cap_half_len - box_z,
        box_qx, box_qy, box_qz, box_qw,
    )

    var pos_x = (ep1[0] + ep2[0]) * Scalar[DTYPE](0.5)
    var pos_y = (ep1[1] + ep2[1]) * Scalar[DTYPE](0.5)
    var pos_z = (ep1[2] + ep2[2]) * Scalar[DTYPE](0.5)
    var hax_x = (ep1[0] - ep2[0]) * Scalar[DTYPE](0.5)
    var hax_y = (ep1[1] - ep2[1]) * Scalar[DTYPE](0.5)
    var hax_z = (ep1[2] - ep2[2]) * Scalar[DTYPE](0.5)

    # ⚠ THE AXIS IN THE BOX. The point of the axis nearest to the box's faces
    # and edges, which is what the search below finds, is the deepest one only
    # while the axis is outside: a capsule through a box gave the distance of
    # the end that sticks out, positive, and no contact. So the capsule is
    # moved out, the short way, until its axis is a radius off the box; it is
    # collided there, and the contacts are put back. MuJoCo has it since 4.1
    # (`026907613`), as a recursion that cannot recurse twice.
    var out_x = Scalar[DTYPE](0)
    var out_y = Scalar[DTYPE](0)
    var out_z = Scalar[DTYPE](0)
    var out_axis = 0
    var shift = segment_box_depth[DTYPE](
        pos_x, pos_y, pos_z, hax_x, hax_y, hax_z, half_x, half_y, half_z,
        out_x, out_y, out_z, out_axis,
    )
    if shift > Scalar[DTYPE](0):
        shift += cap_radius
        pos_x += out_x * shift
        pos_y += out_y * shift
        pos_z += out_z * shift
    else:
        shift = Scalar[DTYPE](0)
    var out_w = rotate_vector_by_quat(
        out_x, out_y, out_z, box_qx, box_qy, box_qz, box_qw,
    )
    var reach = margin + shift

    var cltype = -4
    var clface = -1
    var clcorner = 0
    var cledge = 0
    var bestboxpos = Scalar[DTYPE](0)
    var bestsegmentpos = _capsule_box_best_segment_pos[DTYPE](
        pos_x, pos_y, pos_z, hax_x, hax_y, hax_z, half_x, half_y, half_z,
        cap_radius, reach,
        cltype, clface, clcorner, cledge, bestboxpos,
    )
    if cltype == -4:
        return 0

    var secondpos = _capsule_box_second_pos[DTYPE](
        pos_x, pos_y, pos_z, hax_x, hax_y, hax_z, half_x, half_y, half_z,
        bestsegmentpos, bestboxpos, cltype, clface, clcorner, cledge,
    )

    var n = 0
    for k in range(2):
        var t = bestsegmentpos
        if k == 1:
            if not (secondpos > Scalar[DTYPE](-3)):
                break
            t = bestsegmentpos + secondpos

        var lw = rotate_vector_by_quat(
            pos_x + hax_x * t, pos_y + hax_y * t, pos_z + hax_z * t,
            box_qx, box_qy, box_qz, box_qw,
        )
        var r = box_sphere(
            box_x, box_y, box_z, box_qx, box_qy, box_qz, box_qw,
            half_x, half_y, half_z,
            box_x + lw[0], box_y + lw[1], box_z + lw[2],
            cap_radius,
        )
        # `mjraw_SphereBox` returns nothing at all when the sphere is farther
        # than `margin`; the second point can be rejected while the first is
        # kept, so this is per-point and not a filter on the pair.
        if r[0] > reach:
            continue
        var back = shift * Scalar[DTYPE](0.5)
        dist_out[n] = r[0] - shift
        pos_out[3 * n + 0] = r[1] - out_w[0] * back
        pos_out[3 * n + 1] = r[2] - out_w[1] * back
        pos_out[3 * n + 2] = r[3] - out_w[2] * back
        normal_out[3 * n + 0] = r[4]
        normal_out[3 * n + 1] = r[5]
        normal_out[3 * n + 2] = r[6]
        n += 1

    return n


@always_inline
def _project_box_onto_axis[
    DTYPE: DType
](
    # Box rotation matrix columns (already computed)
    r0_x: Scalar[DTYPE],
    r0_y: Scalar[DTYPE],
    r0_z: Scalar[DTYPE],
    r1_x: Scalar[DTYPE],
    r1_y: Scalar[DTYPE],
    r1_z: Scalar[DTYPE],
    r2_x: Scalar[DTYPE],
    r2_y: Scalar[DTYPE],
    r2_z: Scalar[DTYPE],
    # Box half-extents
    hx: Scalar[DTYPE],
    hy: Scalar[DTYPE],
    hz: Scalar[DTYPE],
    # Axis to project onto
    ax: Scalar[DTYPE],
    ay: Scalar[DTYPE],
    az: Scalar[DTYPE],
) -> Scalar[DTYPE]:
    """Project a box onto an axis and return the half-width of the projection.

    The half-width is: |dot(r0, axis)|*hx + |dot(r1, axis)|*hy + |dot(r2, axis)|*hz
    where r0, r1, r2 are the box's rotation matrix columns.
    """
    return (
        abs(r0_x * ax + r0_y * ay + r0_z * az) * hx
        + abs(r1_x * ax + r1_y * ay + r1_z * az) * hy
        + abs(r2_x * ax + r2_y * ay + r2_z * az) * hz
    )


@always_inline
def _test_sat_axis[
    DTYPE: DType
](
    axis_x: Scalar[DTYPE],
    axis_y: Scalar[DTYPE],
    axis_z: Scalar[DTYPE],
    # Translation between box centers
    t_x: Scalar[DTYPE],
    t_y: Scalar[DTYPE],
    t_z: Scalar[DTYPE],
    # Box A rotation columns
    a0_x: Scalar[DTYPE],
    a0_y: Scalar[DTYPE],
    a0_z: Scalar[DTYPE],
    a1_x: Scalar[DTYPE],
    a1_y: Scalar[DTYPE],
    a1_z: Scalar[DTYPE],
    a2_x: Scalar[DTYPE],
    a2_y: Scalar[DTYPE],
    a2_z: Scalar[DTYPE],
    a_hx: Scalar[DTYPE],
    a_hy: Scalar[DTYPE],
    a_hz: Scalar[DTYPE],
    # Box B rotation columns
    b0_x: Scalar[DTYPE],
    b0_y: Scalar[DTYPE],
    b0_z: Scalar[DTYPE],
    b1_x: Scalar[DTYPE],
    b1_y: Scalar[DTYPE],
    b1_z: Scalar[DTYPE],
    b2_x: Scalar[DTYPE],
    b2_y: Scalar[DTYPE],
    b2_z: Scalar[DTYPE],
    b_hx: Scalar[DTYPE],
    b_hy: Scalar[DTYPE],
    b_hz: Scalar[DTYPE],
    # Output references
    mut min_pen: Scalar[DTYPE],
    mut best_nx: Scalar[DTYPE],
    mut best_ny: Scalar[DTYPE],
    mut best_nz: Scalar[DTYPE],
) -> Bool:
    """Test one SAT axis. Returns True if separated (no collision)."""
    var EPSILON = Scalar[DTYPE](1e-10)

    var axis_len = sqrt(axis_x * axis_x + axis_y * axis_y + axis_z * axis_z)
    if axis_len < EPSILON:
        return False  # Skip degenerate axis

    var inv_len = Scalar[DTYPE](1.0) / axis_len
    var ax = axis_x * inv_len
    var ay = axis_y * inv_len
    var az = axis_z * inv_len

    # Project centers distance onto axis
    var center_dist = t_x * ax + t_y * ay + t_z * az

    # Project both boxes onto axis
    var proj_a = _project_box_onto_axis(
        a0_x,
        a0_y,
        a0_z,
        a1_x,
        a1_y,
        a1_z,
        a2_x,
        a2_y,
        a2_z,
        a_hx,
        a_hy,
        a_hz,
        ax,
        ay,
        az,
    )
    var proj_b = _project_box_onto_axis(
        b0_x,
        b0_y,
        b0_z,
        b1_x,
        b1_y,
        b1_z,
        b2_x,
        b2_y,
        b2_z,
        b_hx,
        b_hy,
        b_hz,
        ax,
        ay,
        az,
    )

    # Gap = |center_dist| - (proj_a + proj_b)
    var gap = abs(center_dist) - (proj_a + proj_b)

    if gap > Scalar[DTYPE](0.0):
        return True  # Separating axis found

    # Track minimum penetration
    var penetration = -gap
    if penetration < min_pen:
        min_pen = penetration
        # Normal should point from A to B
        if center_dist >= Scalar[DTYPE](0.0):
            best_nx = ax
            best_ny = ay
            best_nz = az
        else:
            best_nx = -ax
            best_ny = -ay
            best_nz = -az

    return False


@always_inline
def box_box[
    DTYPE: DType
](
    # Box A
    a_x: Scalar[DTYPE],
    a_y: Scalar[DTYPE],
    a_z: Scalar[DTYPE],
    a_qx: Scalar[DTYPE],
    a_qy: Scalar[DTYPE],
    a_qz: Scalar[DTYPE],
    a_qw: Scalar[DTYPE],
    a_hx: Scalar[DTYPE],
    a_hy: Scalar[DTYPE],
    a_hz: Scalar[DTYPE],
    # Box B
    b_x: Scalar[DTYPE],
    b_y: Scalar[DTYPE],
    b_z: Scalar[DTYPE],
    b_qx: Scalar[DTYPE],
    b_qy: Scalar[DTYPE],
    b_qz: Scalar[DTYPE],
    b_qw: Scalar[DTYPE],
    b_hx: Scalar[DTYPE],
    b_hy: Scalar[DTYPE],
    b_hz: Scalar[DTYPE],
) -> Tuple[
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
    Scalar[DTYPE],
]:
    """Box-box collision detection using Separating Axis Theorem (SAT).

    Tests 15 potential separating axes:
    - 3 face normals from box A
    - 3 face normals from box B
    - 9 edge-edge cross products

    Returns:
        Tuple of (dist, contact_x, contact_y, contact_z, normal_x, normal_y, normal_z):
        - dist: Signed distance (negative = penetration).
        - contact: Approximate contact point (centroid of overlap region).
        - normal: Unit vector pointing from A to B along minimum penetration axis.
    """
    # Compute rotation matrix columns for box A (local axes in world frame)
    var a0 = rotate_vector_by_quat(
        Scalar[DTYPE](1),
        Scalar[DTYPE](0),
        Scalar[DTYPE](0),
        a_qx,
        a_qy,
        a_qz,
        a_qw,
    )
    var a1 = rotate_vector_by_quat(
        Scalar[DTYPE](0),
        Scalar[DTYPE](1),
        Scalar[DTYPE](0),
        a_qx,
        a_qy,
        a_qz,
        a_qw,
    )
    var a2 = rotate_vector_by_quat(
        Scalar[DTYPE](0),
        Scalar[DTYPE](0),
        Scalar[DTYPE](1),
        a_qx,
        a_qy,
        a_qz,
        a_qw,
    )

    # Compute rotation matrix columns for box B
    var b0 = rotate_vector_by_quat(
        Scalar[DTYPE](1),
        Scalar[DTYPE](0),
        Scalar[DTYPE](0),
        b_qx,
        b_qy,
        b_qz,
        b_qw,
    )
    var b1 = rotate_vector_by_quat(
        Scalar[DTYPE](0),
        Scalar[DTYPE](1),
        Scalar[DTYPE](0),
        b_qx,
        b_qy,
        b_qz,
        b_qw,
    )
    var b2 = rotate_vector_by_quat(
        Scalar[DTYPE](0),
        Scalar[DTYPE](0),
        Scalar[DTYPE](1),
        b_qx,
        b_qy,
        b_qz,
        b_qw,
    )

    # Vector from A center to B center
    var t_x = b_x - a_x
    var t_y = b_y - a_y
    var t_z = b_z - a_z

    # Track minimum penetration axis
    var min_pen = Scalar[DTYPE](1e10)  # Large positive = no contact
    var best_nx = Scalar[DTYPE](0.0)
    var best_ny = Scalar[DTYPE](0.0)
    var best_nz = Scalar[DTYPE](1.0)

    # Separated result for early exit
    var SEPARATED = (
        Scalar[DTYPE](1.0),
        a_x,
        a_y,
        a_z,
        Scalar[DTYPE](0),
        Scalar[DTYPE](0),
        Scalar[DTYPE](1),
    )

    # Test 15 axes

    # Box A face normals (3 axes)
    if _test_sat_axis(
        a0[0],
        a0[1],
        a0[2],
        t_x,
        t_y,
        t_z,
        a0[0],
        a0[1],
        a0[2],
        a1[0],
        a1[1],
        a1[2],
        a2[0],
        a2[1],
        a2[2],
        a_hx,
        a_hy,
        a_hz,
        b0[0],
        b0[1],
        b0[2],
        b1[0],
        b1[1],
        b1[2],
        b2[0],
        b2[1],
        b2[2],
        b_hx,
        b_hy,
        b_hz,
        min_pen,
        best_nx,
        best_ny,
        best_nz,
    ):
        return SEPARATED
    if _test_sat_axis(
        a1[0],
        a1[1],
        a1[2],
        t_x,
        t_y,
        t_z,
        a0[0],
        a0[1],
        a0[2],
        a1[0],
        a1[1],
        a1[2],
        a2[0],
        a2[1],
        a2[2],
        a_hx,
        a_hy,
        a_hz,
        b0[0],
        b0[1],
        b0[2],
        b1[0],
        b1[1],
        b1[2],
        b2[0],
        b2[1],
        b2[2],
        b_hx,
        b_hy,
        b_hz,
        min_pen,
        best_nx,
        best_ny,
        best_nz,
    ):
        return SEPARATED
    if _test_sat_axis(
        a2[0],
        a2[1],
        a2[2],
        t_x,
        t_y,
        t_z,
        a0[0],
        a0[1],
        a0[2],
        a1[0],
        a1[1],
        a1[2],
        a2[0],
        a2[1],
        a2[2],
        a_hx,
        a_hy,
        a_hz,
        b0[0],
        b0[1],
        b0[2],
        b1[0],
        b1[1],
        b1[2],
        b2[0],
        b2[1],
        b2[2],
        b_hx,
        b_hy,
        b_hz,
        min_pen,
        best_nx,
        best_ny,
        best_nz,
    ):
        return SEPARATED

    # Box B face normals (3 axes)
    if _test_sat_axis(
        b0[0],
        b0[1],
        b0[2],
        t_x,
        t_y,
        t_z,
        a0[0],
        a0[1],
        a0[2],
        a1[0],
        a1[1],
        a1[2],
        a2[0],
        a2[1],
        a2[2],
        a_hx,
        a_hy,
        a_hz,
        b0[0],
        b0[1],
        b0[2],
        b1[0],
        b1[1],
        b1[2],
        b2[0],
        b2[1],
        b2[2],
        b_hx,
        b_hy,
        b_hz,
        min_pen,
        best_nx,
        best_ny,
        best_nz,
    ):
        return SEPARATED
    if _test_sat_axis(
        b1[0],
        b1[1],
        b1[2],
        t_x,
        t_y,
        t_z,
        a0[0],
        a0[1],
        a0[2],
        a1[0],
        a1[1],
        a1[2],
        a2[0],
        a2[1],
        a2[2],
        a_hx,
        a_hy,
        a_hz,
        b0[0],
        b0[1],
        b0[2],
        b1[0],
        b1[1],
        b1[2],
        b2[0],
        b2[1],
        b2[2],
        b_hx,
        b_hy,
        b_hz,
        min_pen,
        best_nx,
        best_ny,
        best_nz,
    ):
        return SEPARATED
    if _test_sat_axis(
        b2[0],
        b2[1],
        b2[2],
        t_x,
        t_y,
        t_z,
        a0[0],
        a0[1],
        a0[2],
        a1[0],
        a1[1],
        a1[2],
        a2[0],
        a2[1],
        a2[2],
        a_hx,
        a_hy,
        a_hz,
        b0[0],
        b0[1],
        b0[2],
        b1[0],
        b1[1],
        b1[2],
        b2[0],
        b2[1],
        b2[2],
        b_hx,
        b_hy,
        b_hz,
        min_pen,
        best_nx,
        best_ny,
        best_nz,
    ):
        return SEPARATED

    # Edge-edge cross products (9 axes)
    # A0 x B0
    var c_x = a0[1] * b0[2] - a0[2] * b0[1]
    var c_y = a0[2] * b0[0] - a0[0] * b0[2]
    var c_z = a0[0] * b0[1] - a0[1] * b0[0]
    if _test_sat_axis(
        c_x,
        c_y,
        c_z,
        t_x,
        t_y,
        t_z,
        a0[0],
        a0[1],
        a0[2],
        a1[0],
        a1[1],
        a1[2],
        a2[0],
        a2[1],
        a2[2],
        a_hx,
        a_hy,
        a_hz,
        b0[0],
        b0[1],
        b0[2],
        b1[0],
        b1[1],
        b1[2],
        b2[0],
        b2[1],
        b2[2],
        b_hx,
        b_hy,
        b_hz,
        min_pen,
        best_nx,
        best_ny,
        best_nz,
    ):
        return SEPARATED

    # A0 x B1
    c_x = a0[1] * b1[2] - a0[2] * b1[1]
    c_y = a0[2] * b1[0] - a0[0] * b1[2]
    c_z = a0[0] * b1[1] - a0[1] * b1[0]
    if _test_sat_axis(
        c_x,
        c_y,
        c_z,
        t_x,
        t_y,
        t_z,
        a0[0],
        a0[1],
        a0[2],
        a1[0],
        a1[1],
        a1[2],
        a2[0],
        a2[1],
        a2[2],
        a_hx,
        a_hy,
        a_hz,
        b0[0],
        b0[1],
        b0[2],
        b1[0],
        b1[1],
        b1[2],
        b2[0],
        b2[1],
        b2[2],
        b_hx,
        b_hy,
        b_hz,
        min_pen,
        best_nx,
        best_ny,
        best_nz,
    ):
        return SEPARATED

    # A0 x B2
    c_x = a0[1] * b2[2] - a0[2] * b2[1]
    c_y = a0[2] * b2[0] - a0[0] * b2[2]
    c_z = a0[0] * b2[1] - a0[1] * b2[0]
    if _test_sat_axis(
        c_x,
        c_y,
        c_z,
        t_x,
        t_y,
        t_z,
        a0[0],
        a0[1],
        a0[2],
        a1[0],
        a1[1],
        a1[2],
        a2[0],
        a2[1],
        a2[2],
        a_hx,
        a_hy,
        a_hz,
        b0[0],
        b0[1],
        b0[2],
        b1[0],
        b1[1],
        b1[2],
        b2[0],
        b2[1],
        b2[2],
        b_hx,
        b_hy,
        b_hz,
        min_pen,
        best_nx,
        best_ny,
        best_nz,
    ):
        return SEPARATED

    # A1 x B0
    c_x = a1[1] * b0[2] - a1[2] * b0[1]
    c_y = a1[2] * b0[0] - a1[0] * b0[2]
    c_z = a1[0] * b0[1] - a1[1] * b0[0]
    if _test_sat_axis(
        c_x,
        c_y,
        c_z,
        t_x,
        t_y,
        t_z,
        a0[0],
        a0[1],
        a0[2],
        a1[0],
        a1[1],
        a1[2],
        a2[0],
        a2[1],
        a2[2],
        a_hx,
        a_hy,
        a_hz,
        b0[0],
        b0[1],
        b0[2],
        b1[0],
        b1[1],
        b1[2],
        b2[0],
        b2[1],
        b2[2],
        b_hx,
        b_hy,
        b_hz,
        min_pen,
        best_nx,
        best_ny,
        best_nz,
    ):
        return SEPARATED

    # A1 x B1
    c_x = a1[1] * b1[2] - a1[2] * b1[1]
    c_y = a1[2] * b1[0] - a1[0] * b1[2]
    c_z = a1[0] * b1[1] - a1[1] * b1[0]
    if _test_sat_axis(
        c_x,
        c_y,
        c_z,
        t_x,
        t_y,
        t_z,
        a0[0],
        a0[1],
        a0[2],
        a1[0],
        a1[1],
        a1[2],
        a2[0],
        a2[1],
        a2[2],
        a_hx,
        a_hy,
        a_hz,
        b0[0],
        b0[1],
        b0[2],
        b1[0],
        b1[1],
        b1[2],
        b2[0],
        b2[1],
        b2[2],
        b_hx,
        b_hy,
        b_hz,
        min_pen,
        best_nx,
        best_ny,
        best_nz,
    ):
        return SEPARATED

    # A1 x B2
    c_x = a1[1] * b2[2] - a1[2] * b2[1]
    c_y = a1[2] * b2[0] - a1[0] * b2[2]
    c_z = a1[0] * b2[1] - a1[1] * b2[0]
    if _test_sat_axis(
        c_x,
        c_y,
        c_z,
        t_x,
        t_y,
        t_z,
        a0[0],
        a0[1],
        a0[2],
        a1[0],
        a1[1],
        a1[2],
        a2[0],
        a2[1],
        a2[2],
        a_hx,
        a_hy,
        a_hz,
        b0[0],
        b0[1],
        b0[2],
        b1[0],
        b1[1],
        b1[2],
        b2[0],
        b2[1],
        b2[2],
        b_hx,
        b_hy,
        b_hz,
        min_pen,
        best_nx,
        best_ny,
        best_nz,
    ):
        return SEPARATED

    # A2 x B0
    c_x = a2[1] * b0[2] - a2[2] * b0[1]
    c_y = a2[2] * b0[0] - a2[0] * b0[2]
    c_z = a2[0] * b0[1] - a2[1] * b0[0]
    if _test_sat_axis(
        c_x,
        c_y,
        c_z,
        t_x,
        t_y,
        t_z,
        a0[0],
        a0[1],
        a0[2],
        a1[0],
        a1[1],
        a1[2],
        a2[0],
        a2[1],
        a2[2],
        a_hx,
        a_hy,
        a_hz,
        b0[0],
        b0[1],
        b0[2],
        b1[0],
        b1[1],
        b1[2],
        b2[0],
        b2[1],
        b2[2],
        b_hx,
        b_hy,
        b_hz,
        min_pen,
        best_nx,
        best_ny,
        best_nz,
    ):
        return SEPARATED

    # A2 x B1
    c_x = a2[1] * b1[2] - a2[2] * b1[1]
    c_y = a2[2] * b1[0] - a2[0] * b1[2]
    c_z = a2[0] * b1[1] - a2[1] * b1[0]
    if _test_sat_axis(
        c_x,
        c_y,
        c_z,
        t_x,
        t_y,
        t_z,
        a0[0],
        a0[1],
        a0[2],
        a1[0],
        a1[1],
        a1[2],
        a2[0],
        a2[1],
        a2[2],
        a_hx,
        a_hy,
        a_hz,
        b0[0],
        b0[1],
        b0[2],
        b1[0],
        b1[1],
        b1[2],
        b2[0],
        b2[1],
        b2[2],
        b_hx,
        b_hy,
        b_hz,
        min_pen,
        best_nx,
        best_ny,
        best_nz,
    ):
        return SEPARATED

    # A2 x B2
    c_x = a2[1] * b2[2] - a2[2] * b2[1]
    c_y = a2[2] * b2[0] - a2[0] * b2[2]
    c_z = a2[0] * b2[1] - a2[1] * b2[0]
    if _test_sat_axis(
        c_x,
        c_y,
        c_z,
        t_x,
        t_y,
        t_z,
        a0[0],
        a0[1],
        a0[2],
        a1[0],
        a1[1],
        a1[2],
        a2[0],
        a2[1],
        a2[2],
        a_hx,
        a_hy,
        a_hz,
        b0[0],
        b0[1],
        b0[2],
        b1[0],
        b1[1],
        b1[2],
        b2[0],
        b2[1],
        b2[2],
        b_hx,
        b_hy,
        b_hz,
        min_pen,
        best_nx,
        best_ny,
        best_nz,
    ):
        return SEPARATED

    # No separating axis found - boxes are colliding
    # Signed distance is negative penetration
    var dist = -min_pen

    # Contact point: approximate as midpoint between centers
    var contact_x = (a_x + b_x) * Scalar[DTYPE](0.5)
    var contact_y = (a_y + b_y) * Scalar[DTYPE](0.5)
    var contact_z = (a_z + b_z) * Scalar[DTYPE](0.5)

    return (dist, contact_x, contact_y, contact_z, best_nx, best_ny, best_nz)


# =============================================================================
# box/box CONTACT MANIFOLD (port of MuJoCo's `_boxbox`, both paths)
# =============================================================================

# Upper bound on the points either path can produce before filtering, and a
# real bound rather than a cap: at most 8 from clipping the incident face's
# four edges against the reference face (2 crossings per edge), 4 from
# reference-face corners inside the incident face, and 4 incident-face corners.

# MuJoCo's mjMINVAL.
comptime _BB_MINVAL: Float64 = 1e-15


@always_inline
def _bb_quat_mat[
    DTYPE: DType
](
    qx: Scalar[DTYPE], qy: Scalar[DTYPE], qz: Scalar[DTYPE], qw: Scalar[DTYPE]
) -> Array[Scalar[DTYPE], 9]:
    """Rotation matrix, ROW-MAJOR (`m[3 * row + col]`), matching MuJoCo's
    `geom_xmat` layout so the transcribed index arithmetic carries over."""
    var c0 = rotate_vector_by_quat(
        Scalar[DTYPE](1), Scalar[DTYPE](0), Scalar[DTYPE](0), qx, qy, qz, qw
    )
    var c1 = rotate_vector_by_quat(
        Scalar[DTYPE](0), Scalar[DTYPE](1), Scalar[DTYPE](0), qx, qy, qz, qw
    )
    var c2 = rotate_vector_by_quat(
        Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](1), qx, qy, qz, qw
    )
    var m = Array[Scalar[DTYPE], 9](fill=Scalar[DTYPE](0))
    m[0] = c0[0]
    m[1] = c1[0]
    m[2] = c2[0]
    m[3] = c0[1]
    m[4] = c1[1]
    m[5] = c2[1]
    m[6] = c0[2]
    m[7] = c1[2]
    m[8] = c2[2]
    return m^


# =============================================================================
# box / box — MuJoCo 3.12's `mjc_BoxBox` (engine_collision_box.c:697-1068)
# =============================================================================
#
# ⚠ REWRITTEN 2026-09-12 (AUD-31, docs/PHYSICS3D_MUJOCO_312_AUDIT.md). The
# previous manifold was a port of 3.6.0's ODE-derived `_boxbox` (a 15-axis
# SAT, an incident-face clip on the face path, a 1..6-point clipped manifold on
# the edge path, and a post-filter). 3.12 replaced it with a clean SAT
# (commit 86e98601) and shipped two fixes on top: near-degenerate face clipping
# with positive margin (8655446f) and penetrations deeper than a box's smallest
# half-size producing no contacts (fb07a9ca). The runtime pixi ships is 3.12,
# so the two gates written against it (`test_box_box_sweep`,
# `test_jaco_contacts_vs_mujoco`) went red on the release change alone.
#
# The algorithm, from the reference's own header:
#
#  Stage 1, separating-axis test: the axis of maximum separation among 15
#  candidates (3 face normals per box, 9 edge cross products). Separated by
#  more than margin along any axis => no contact. Face axes are preferred on
#  near-ties: a face yields a multi-point manifold, which the solver strongly
#  prefers over a single edge contact of nearly identical depth.
#
#  Stage 2, manifold: on a FACE axis the owner of the face is the reference
#  box; the incident box's face least aligned with the reference normal is
#  clipped against the four side planes of the reference face
#  (Sutherland-Hodgman) and EVERY clipped vertex within the margin band is a
#  contact (<= mjBOXBOX_MAXVERT). On an EDGE axis the contact is the midpoint
#  of the closest-point pair between the two supporting edges: ONE point.
#
# Contract (unchanged for the caller, `_box_box_contacts`): returns MuJoCo's
# `code` — -1 separated, 0..2 face of A, 3..5 face of B, >= 6 edge pair — and
# writes `n_out` points sharing `normal_out`, which points from A to B.

# mjBOXBOX_MAXVERT: a 4-gon clipped by 4 half-planes has at most 8 vertices
comptime BB_MAX_POINTS: Int = 12


@always_inline
def _bb_put3[
    DTYPE: DType
](
    mut arr: Array[Scalar[DTYPE], 3 * BB_MAX_POINTS],
    slot: Int,
    x: Scalar[DTYPE],
    y: Scalar[DTYPE],
    z: Scalar[DTYPE],
):
    """`arr[3*slot : 3*slot+3] = (x, y, z)` for a RUNTIME slot, written as a
    dispatch over the fixed slots so every array index is a constant — see
    the storage note in `box_box_manifold`."""
    comptime for m in range(BB_MAX_POINTS):
        if slot == m:
            arr[3 * m + 0] = x
            arr[3 * m + 1] = y
            arr[3 * m + 2] = z


@always_inline
def _bb_clip_half_plane[
    DTYPE: DType, COORD: Int
](
    nin: Int,
    mut cur: Array[Scalar[DTYPE], 3 * BB_MAX_POINTS],
    sign: Scalar[DTYPE],
    limit: Scalar[DTYPE],
) -> Int:
    """`clipHalfPlane`: clip the polygon in `cur` (nin vertices, (x, y, z)
    with z carried as an attribute) against `sign*v[COORD] <= limit`.
    Untouched when every vertex is already inside (the resting case);
    otherwise rewritten in place. Returns the vertex count.

    ⚠ UNROLLED OVER THE `BB_MAX_POINTS` SLOTS with `k < nin` guards, and the
    output slot written through `_bb_put3`: no array here is indexed by a
    runtime value (the Metal storage defect — see `box_box_manifold`). The
    vertex order, the emitted points and their arithmetic are the loop
    form's. The reference swaps two buffers instead of copying; a 36-scalar
    copy is the price of not carrying a pointer pair through Mojo."""
    var d = Array[Scalar[DTYPE], BB_MAX_POINTS](fill=Scalar[DTYPE](0))
    var all_inside = True
    comptime for k in range(BB_MAX_POINTS):
        if k < nin:
            d[k] = sign * cur[3 * k + COORD] - limit
            if d[k] > Scalar[DTYPE](0):
                all_inside = False
    if all_inside:
        return nin

    var out = Array[Scalar[DTYPE], 3 * BB_MAX_POINTS](fill=Scalar[DTYPE](0))
    var nout = 0
    comptime for k in range(BB_MAX_POINTS):
        if k < nin:
            # the successor vertex: k+1, or 0 closing the polygon
            var dp = d[k]
            var dq = d[0]
            var q0 = cur[0]
            var q1 = cur[1]
            var q2 = cur[2]
            comptime if k + 1 < BB_MAX_POINTS:
                if k + 1 != nin:
                    dq = d[k + 1]
                    q0 = cur[3 * (k + 1) + 0]
                    q1 = cur[3 * (k + 1) + 1]
                    q2 = cur[3 * (k + 1) + 2]
            # emit p if inside
            if dp <= Scalar[DTYPE](0) and nout < BB_MAX_POINTS:
                _bb_put3[DTYPE](
                    out, nout, cur[3 * k + 0], cur[3 * k + 1], cur[3 * k + 2]
                )
                nout += 1
            # emit the intersection if the edge strictly crosses the plane
            if (
                (dp < Scalar[DTYPE](0) and dq > Scalar[DTYPE](0))
                or (dp > Scalar[DTYPE](0) and dq < Scalar[DTYPE](0))
            ) and nout < BB_MAX_POINTS:
                var t = dp / (dp - dq)
                _bb_put3[DTYPE](
                    out,
                    nout,
                    cur[3 * k + 0] + t * (q0 - cur[3 * k + 0]),
                    cur[3 * k + 1] + t * (q1 - cur[3 * k + 1]),
                    cur[3 * k + 2] + t * (q2 - cur[3 * k + 2]),
                )
                nout += 1
    comptime for i in range(3 * BB_MAX_POINTS):
        if i < 3 * nout:
            cur[i] = out[i]
    return nout


@always_inline
def _bb_clip[
    DTYPE: DType
](x: Scalar[DTYPE], lo: Scalar[DTYPE], hi: Scalar[DTYPE]) -> Scalar[DTYPE]:
    """`mju_clip`."""
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


@always_inline
def _bb_edge_contact[
    DTYPE: DType, I: Int, J: Int
](
    rot: Array[Scalar[DTYPE], 9],
    size1: Array[Scalar[DTYPE], 3],
    size2: Array[Scalar[DTYPE], 3],
    pos21: Array[Scalar[DTYPE], 3],
    mat1: Array[Scalar[DTYPE], 9],
    a_x: Scalar[DTYPE],
    a_y: Scalar[DTYPE],
    a_z: Scalar[DTYPE],
    septol: Scalar[DTYPE],
    mut n_out: Int,
    mut dist_out: Array[Scalar[DTYPE], BB_MAX_POINTS],
    mut pos_out: Array[Scalar[DTYPE], 3 * BB_MAX_POINTS],
    mut normal_out: Array[Scalar[DTYPE], 3],
) -> Bool:
    """Stage 2a of `box_box_manifold` for the edge pair (I of box1, J of
    box2), both COMPTIME — so every index below is a constant (the Metal
    storage note there). False = separated along the axis. Transcribed from
    the loop form it replaces, statement for statement."""
    comptime MAXVAL = Scalar[DTYPE](1e10)
    comptime MINVAL = Scalar[DTYPE](1e-15)
    comptime SGNEPS = Scalar[DTYPE](1e-5) if DTYPE == DType.float32 else Scalar[DTYPE](1e-9)
    comptime I1 = (I + 1) % 3
    comptime I2 = (I + 2) % 3
    comptime J1 = (J + 1) % 3
    comptime J2 = (J + 2) % 3

    # unit separating axis in box1 frame, oriented from box1 toward box2
    var axis = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    axis[I] = Scalar[DTYPE](0)
    axis[I1] = -rot[3 * I2 + J]
    axis[I2] = rot[3 * I1 + J]
    var an = sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2])
    if an > MINVAL:
        axis[0] /= an
        axis[1] /= an
        axis[2] /= an
    if axis[0] * pos21[0] + axis[1] * pos21[1] + axis[2] * pos21[2] < Scalar[DTYPE](0):
        axis[0] = -axis[0]
        axis[1] = -axis[1]
        axis[2] = -axis[2]

    # the axis in box2 coordinates
    var a2 = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    comptime for c in range(3):
        a2[c] = axis[0] * rot[0 + c] + axis[1] * rot[3 + c] + axis[2] * rot[6 + c]

    # a near-zero component makes the supporting-corner sign ambiguous —
    # both edges support the axis — so both signs are tried (at most one
    # per box) and the closest witness pair is kept. `amb*_1` / `amb*_2`
    # name WHICH component (I1/I2, J1/J2) where the loop form kept an index.
    var amb1_1 = False
    var amb1_2 = False
    if abs(axis[I1]) < SGNEPS:
        amb1_1 = True
    elif abs(axis[I2]) < SGNEPS:
        amb1_2 = True
    var amb2_1 = False
    var amb2_2 = False
    if abs(a2[J1]) < SGNEPS:
        amb2_1 = True
    elif abs(a2[J2]) < SGNEPS:
        amb2_2 = True

    var d2 = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    d2[0] = rot[0 + J]
    d2[1] = rot[3 + J]
    d2[2] = rot[6 + J]
    var b = d2[I]  # d1 . d2 with d1 = e_I
    var denom = Scalar[DTYPE](1) - b * b

    var w1 = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    var w2 = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    var best_d2 = MAXVAL
    var nv1 = 2 if (amb1_1 or amb1_2) else 1
    var nv2 = 2 if (amb2_1 or amb2_2) else 1
    for v1 in range(nv1):
        for v2 in range(nv2):
            # corner of the box1 edge: support along +axis
            var c1 = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
            c1[I] = Scalar[DTYPE](0)
            c1[I1] = size1[I1] if axis[I1] >= Scalar[DTYPE](0) else -size1[I1]
            c1[I2] = size1[I2] if axis[I2] >= Scalar[DTYPE](0) else -size1[I2]
            if v1 == 1:
                if amb1_1:
                    c1[I1] = -c1[I1]
                elif amb1_2:
                    c1[I2] = -c1[I2]
            # corner of the box2 edge: support along -axis, box2 coords
            var cc = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
            cc[J] = Scalar[DTYPE](0)
            cc[J1] = -size2[J1] if a2[J1] >= Scalar[DTYPE](0) else size2[J1]
            cc[J2] = -size2[J2] if a2[J2] >= Scalar[DTYPE](0) else size2[J2]
            if v2 == 1:
                if amb2_1:
                    cc[J1] = -cc[J1]
                elif amb2_2:
                    cc[J2] = -cc[J2]
            var c2 = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
            comptime for r in range(3):
                c2[r] = (
                    rot[3 * r + 0] * cc[0]
                    + rot[3 * r + 1] * cc[1]
                    + rot[3 * r + 2] * cc[2]
                    + pos21[r]
                )

            # closest points between the two edge segments
            var e0 = c2[0] - c1[0]
            var e1 = c2[1] - c1[1]
            var e2 = c2[2] - c1[2]
            var d1e = e0
            comptime if I == 1:
                d1e = e1
            elif I == 2:
                d1e = e2
            var d2e = d2[0] * e0 + d2[1] * e1 + d2[2] * e2
            var s = Scalar[DTYPE](0) if denom < MINVAL else (d1e - b * d2e) / denom
            # clamp into the segments, each clamp re-solving the other
            s = _bb_clip[DTYPE](s, -size1[I], size1[I])
            var t = _bb_clip[DTYPE](b * s - d2e, -size2[J], size2[J])
            s = _bb_clip[DTYPE](d1e + b * t, -size1[I], size1[I])

            var p1 = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
            var p2 = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
            comptime for r in range(3):
                p1[r] = c1[r]
                p2[r] = c2[r] + d2[r] * t
            p1[I] += s
            var g0 = p2[0] - p1[0]
            var g1 = p2[1] - p1[1]
            var g2 = p2[2] - p1[2]
            var gap2 = g0 * g0 + g1 * g1 + g2 * g2
            if gap2 < best_d2:
                best_d2 = gap2
                comptime for r in range(3):
                    w1[r] = p1[r]
                    w2[r] = p2[r]

    # signed distance along the axis
    var dist = (
        (w2[0] - w1[0]) * axis[0]
        + (w2[1] - w1[1]) * axis[1]
        + (w2[2] - w1[2]) * axis[2]
    )
    if dist > septol:
        return False

    # contact at the midpoint of the witness pair
    var mid0 = Scalar[DTYPE](0.5) * (w1[0] + w2[0])
    var mid1 = Scalar[DTYPE](0.5) * (w1[1] + w2[1])
    var mid2 = Scalar[DTYPE](0.5) * (w1[2] + w2[2])
    dist_out[0] = dist
    pos_out[0] = mat1[0] * mid0 + mat1[1] * mid1 + mat1[2] * mid2 + a_x
    pos_out[1] = mat1[3] * mid0 + mat1[4] * mid1 + mat1[5] * mid2 + a_y
    pos_out[2] = mat1[6] * mid0 + mat1[7] * mid1 + mat1[8] * mid2 + a_z
    normal_out[0] = mat1[0] * axis[0] + mat1[1] * axis[1] + mat1[2] * axis[2]
    normal_out[1] = mat1[3] * axis[0] + mat1[4] * axis[1] + mat1[5] * axis[2]
    normal_out[2] = mat1[6] * axis[0] + mat1[7] * axis[1] + mat1[8] * axis[2]
    n_out = 1
    return True


@always_inline
def _bb_face_contact[
    DTYPE: DType, CODE: Int
](
    rot: Array[Scalar[DTYPE], 9],
    size1: Array[Scalar[DTYPE], 3],
    size2: Array[Scalar[DTYPE], 3],
    pos21: Array[Scalar[DTYPE], 3],
    pos12: Array[Scalar[DTYPE], 3],
    mat1: Array[Scalar[DTYPE], 9],
    mat2: Array[Scalar[DTYPE], 9],
    a_x: Scalar[DTYPE],
    a_y: Scalar[DTYPE],
    a_z: Scalar[DTYPE],
    b_x: Scalar[DTYPE],
    b_y: Scalar[DTYPE],
    b_z: Scalar[DTYPE],
    margin: Scalar[DTYPE],
    mut n_out: Int,
    mut dist_out: Array[Scalar[DTYPE], BB_MAX_POINTS],
    mut pos_out: Array[Scalar[DTYPE], 3 * BB_MAX_POINTS],
    mut normal_out: Array[Scalar[DTYPE], 3],
) -> Bool:
    """Stage 2b of `box_box_manifold` for the face axis CODE (0..2 of box1,
    3..5 of box2), COMPTIME — so the reference box, its face axis and the
    two in-plane axes are constants; the incident face (`binc`, runtime)
    dispatches over its three values, and the clipped polygon is written
    through fixed slots. False = no vertex in the margin band. Transcribed
    from the loop form it replaces, statement for statement."""
    comptime DUPEPS = Scalar[DTYPE](1e-10) if DTYPE == DType.float32 else Scalar[DTYPE](1e-14)
    comptime REF1 = CODE < 3
    comptime A = CODE if CODE < 3 else CODE - 3
    comptime AXI = (A + 1) % 3
    comptime AYI = (A + 2) % 3

    # reference box: owner of the winning face; incident box: the other one
    var sizeref = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    var sizeinc = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    var posoi = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    comptime for r in range(3):
        comptime if REF1:
            sizeref[r] = size1[r]
            sizeinc[r] = size2[r]
            posoi[r] = pos21[r]  # incident centre, ref frame
        else:
            sizeref[r] = size2[r]
            sizeinc[r] = size1[r]
            posoi[r] = pos12[r]

    # incident box axes in the reference frame: rinc(r, c) = component r of
    # incident axis c
    var rinc = Array[Scalar[DTYPE], 9](fill=Scalar[DTYPE](0))
    comptime for r in range(3):
        comptime for c in range(3):
            comptime if REF1:
                rinc[3 * r + c] = rot[3 * r + c]
            else:
                rinc[3 * r + c] = rot[3 * c + r]

    # face direction: +1 if the incident box lies along +a, else -1
    var sgn = Scalar[DTYPE](1) if posoi[A] >= Scalar[DTYPE](0) else Scalar[DTYPE](-1)

    # incident face: the face most opposed to the reference normal
    # (`best` carries |rinc(A, binc)|, which the loop form re-read)
    var binc = 0
    var best = abs(rinc[3 * A + 0])
    if abs(rinc[3 * A + 1]) > best:
        binc = 1
        best = abs(rinc[3 * A + 1])
    if abs(rinc[3 * A + 2]) > best:
        binc = 2
    var rinc_ab = rinc[3 * A + 0]
    if binc == 1:
        rinc_ab = rinc[3 * A + 1]
    elif binc == 2:
        rinc_ab = rinc[3 * A + 2]
    var tinc = (
        Scalar[DTYPE](-1)
        if sgn * rinc_ab > Scalar[DTYPE](0)
        else Scalar[DTYPE](1)
    )

    # corners of the incident face in reference frame, cyclic winding, as
    # (x, y) = the two non-a reference axes and z = signed height above the
    # reference face plane (negative = inside the reference box)
    var cx = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    var du = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    var dv = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    comptime for bb in range(3):
        if binc == bb:
            comptime for r in range(3):
                comptime C = AXI if r == 0 else (AYI if r == 1 else A)
                cx[r] = posoi[C] + tinc * sizeinc[bb] * rinc[3 * C + bb]
                du[r] = sizeinc[(bb + 1) % 3] * rinc[3 * C + (bb + 1) % 3]
                dv[r] = sizeinc[(bb + 2) % 3] * rinc[3 * C + (bb + 2) % 3]
    cx[2] = sgn * cx[2] - sizeref[A]
    du[2] *= sgn
    dv[2] *= sgn
    var poly = Array[Scalar[DTYPE], 3 * BB_MAX_POINTS](fill=Scalar[DTYPE](0))
    # corner signs (1,1), (-1,1), (-1,-1), (1,-1)
    comptime for k in range(4):
        comptime SU = 1.0 if (k == 0 or k == 3) else -1.0
        comptime SV = 1.0 if (k == 0 or k == 1) else -1.0
        poly[3 * k + 0] = cx[0] + Scalar[DTYPE](SU) * du[0] + Scalar[DTYPE](SV) * dv[0]
        poly[3 * k + 1] = cx[1] + Scalar[DTYPE](SU) * du[1] + Scalar[DTYPE](SV) * dv[1]
        poly[3 * k + 2] = cx[2] + Scalar[DTYPE](SU) * du[2] + Scalar[DTYPE](SV) * dv[2]

    # clip against the four side planes of the reference face
    var nvert = 4
    nvert = _bb_clip_half_plane[DTYPE, 0](nvert, poly, Scalar[DTYPE](1), sizeref[AXI])
    nvert = _bb_clip_half_plane[DTYPE, 0](nvert, poly, Scalar[DTYPE](-1), sizeref[AXI])
    nvert = _bb_clip_half_plane[DTYPE, 1](nvert, poly, Scalar[DTYPE](1), sizeref[AYI])
    nvert = _bb_clip_half_plane[DTYPE, 1](nvert, poly, Scalar[DTYPE](-1), sizeref[AYI])

    # accept vertices within the margin band, dropping near-duplicates
    # produced by clipping at polygon corners
    var accepted = Array[Scalar[DTYPE], 3 * BB_MAX_POINTS](fill=Scalar[DTYPE](0))
    var naccept = 0
    var dupe2 = DUPEPS * (sizeref[AXI] * sizeref[AXI] + sizeref[AYI] * sizeref[AYI])
    comptime for k in range(BB_MAX_POINTS):
        if k < nvert and not (poly[3 * k + 2] > margin):
            var dupe = False
            comptime for q in range(BB_MAX_POINTS):
                if q < naccept and not dupe:
                    var ddx = accepted[3 * q + 0] - poly[3 * k + 0]
                    var ddy = accepted[3 * q + 1] - poly[3 * k + 1]
                    if ddx * ddx + ddy * ddy < dupe2:
                        dupe = True
            if not dupe:
                _bb_put3[DTYPE](
                    accepted, naccept,
                    poly[3 * k + 0], poly[3 * k + 1], poly[3 * k + 2],
                )
                naccept += 1
    if naccept == 0:
        return False

    # world normal from geom1 to geom2: +sgn*a of the reference frame when
    # box1 is the reference, opposite when box2 is
    comptime if REF1:
        var nsign = sgn
        normal_out[0] = nsign * mat1[3 * 0 + A]
        normal_out[1] = nsign * mat1[3 * 1 + A]
        normal_out[2] = nsign * mat1[3 * 2 + A]
    else:
        var nsign = -sgn
        normal_out[0] = nsign * mat2[3 * 0 + A]
        normal_out[1] = nsign * mat2[3 * 1 + A]
        normal_out[2] = nsign * mat2[3 * 2 + A]

    comptime for k in range(BB_MAX_POINTS):
        if k < naccept:
            # on the clipped incident polygon in (x, y), midway between the
            # reference face plane and the incident surface along the face axis
            var posc = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
            posc[AXI] = accepted[3 * k + 0]
            posc[AYI] = accepted[3 * k + 1]
            posc[A] = sgn * (sizeref[A] + Scalar[DTYPE](0.5) * accepted[3 * k + 2])
            dist_out[k] = accepted[3 * k + 2]
            comptime if REF1:
                pos_out[3 * k + 0] = (
                    mat1[0] * posc[0] + mat1[1] * posc[1] + mat1[2] * posc[2] + a_x
                )
                pos_out[3 * k + 1] = (
                    mat1[3] * posc[0] + mat1[4] * posc[1] + mat1[5] * posc[2] + a_y
                )
                pos_out[3 * k + 2] = (
                    mat1[6] * posc[0] + mat1[7] * posc[1] + mat1[8] * posc[2] + a_z
                )
            else:
                pos_out[3 * k + 0] = (
                    mat2[0] * posc[0] + mat2[1] * posc[1] + mat2[2] * posc[2] + b_x
                )
                pos_out[3 * k + 1] = (
                    mat2[3] * posc[0] + mat2[4] * posc[1] + mat2[5] * posc[2] + b_y
                )
                pos_out[3 * k + 2] = (
                    mat2[6] * posc[0] + mat2[7] * posc[1] + mat2[8] * posc[2] + b_z
                )
    n_out = naccept
    return True


@always_inline
def box_box_manifold[
    DTYPE: DType
](
    # Box A (MuJoCo's geom 1)
    a_x: Scalar[DTYPE],
    a_y: Scalar[DTYPE],
    a_z: Scalar[DTYPE],
    a_qx: Scalar[DTYPE],
    a_qy: Scalar[DTYPE],
    a_qz: Scalar[DTYPE],
    a_qw: Scalar[DTYPE],
    a_hx: Scalar[DTYPE],
    a_hy: Scalar[DTYPE],
    a_hz: Scalar[DTYPE],
    # Box B (MuJoCo's geom 2)
    b_x: Scalar[DTYPE],
    b_y: Scalar[DTYPE],
    b_z: Scalar[DTYPE],
    b_qx: Scalar[DTYPE],
    b_qy: Scalar[DTYPE],
    b_qz: Scalar[DTYPE],
    b_qw: Scalar[DTYPE],
    b_hx: Scalar[DTYPE],
    b_hy: Scalar[DTYPE],
    b_hz: Scalar[DTYPE],
    margin: Scalar[DTYPE],
    mut n_out: Int,
    mut dist_out: Array[Scalar[DTYPE], BB_MAX_POINTS],
    mut pos_out: Array[Scalar[DTYPE], 3 * BB_MAX_POINTS],
    mut normal_out: Array[Scalar[DTYPE], 3],
) -> Int:
    """Full contact MANIFOLD for a box pair — MuJoCo 3.12's `mjc_BoxBox`,
    transcribed (engine_collision_box.c:697-1068). See the header above.

    Returns MuJoCo's `code`:

        -1        separated; nothing written
        0 .. 2    FACE axis of A; 3 .. 5 FACE axis of B — `n_out` (<= 12)
                  clipped vertices, sharing `normal_out`
        >= 6      EDGE axis `6 + 3*i + j` — exactly ONE point

    `normal_out` points from A to B, the convention every primitive in this
    file follows. `dist_out[k]` is the signed distance between the surfaces
    along the normal and `pos_out` sits midway between them.

    Rounding scales are the reference's, selected by DTYPE (`mjUSESINGLE`
    values for float32).
    """
    n_out = 0

    comptime MAXVAL = Scalar[DTYPE](1e10)
    comptime MINVAL = Scalar[DTYPE](1e-15)
    comptime EDGEBIAS = Scalar[DTYPE](1e-6)
    comptime SEPEPS = Scalar[DTYPE](1e-6) if DTYPE == DType.float32 else Scalar[DTYPE](1e-13)
    comptime PAREPS = Scalar[DTYPE](1e-7) if DTYPE == DType.float32 else Scalar[DTYPE](1e-16)
    comptime SGNEPS = Scalar[DTYPE](1e-5) if DTYPE == DType.float32 else Scalar[DTYPE](1e-9)
    comptime DUPEPS = Scalar[DTYPE](1e-10) if DTYPE == DType.float32 else Scalar[DTYPE](1e-14)

    var mat1 = _bb_quat_mat[DTYPE](a_qx, a_qy, a_qz, a_qw)
    var mat2 = _bb_quat_mat[DTYPE](b_qx, b_qy, b_qz, b_qw)

    var size1 = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    size1[0] = a_hx
    size1[1] = a_hy
    size1[2] = a_hz
    var size2 = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    size2[0] = b_hx
    size2[1] = b_hy
    size2[2] = b_hz

    # rot: box2 axes in box1 frame (columns); pos21: box2 centre in box1 frame;
    # pos12: box1 centre in box2 frame. All row-major, `m[3*r + c]`.
    var dx = b_x - a_x
    var dy = b_y - a_y
    var dz = b_z - a_z
    # ⚠⚠ NO PER-THREAD ARRAY IN THIS FUNCTION IS INDEXED BY A RUNTIME VALUE
    # (2026-09-16). On Metal, inside the block collision kernel, a small
    # per-thread `Array` read at a runtime index returned the wrong value and
    # the separating-axis test picked an EDGE axis (code 7) for a box resting
    # flat on a box — distance 0.0, one point, dropped by the margin test, so
    # `test_box_box_sap_gpu_parity` read 0 contacts where the CPU reads 4 and
    # LIBERO props fell through tables. The storage class is the defect
    # (`_sel3`'s note, defect 27; `feedback_metal_wide_per_thread_inlinearray
    # _miscompute`), not the algorithm: every fixed-count loop over axes is
    # `comptime for` so its indices are constants, and every choice that
    # depends on the WINNING axis dispatches over its few possible values.
    # The arithmetic, its order and MuJoCo's transcription are unchanged.
    var pos21 = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    var pos12 = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    comptime for i in range(3):
        pos21[i] = mat1[i] * dx + mat1[3 + i] * dy + mat1[6 + i] * dz
        pos12[i] = -(mat2[i] * dx + mat2[3 + i] * dy + mat2[6 + i] * dz)
    var rot = Array[Scalar[DTYPE], 9](fill=Scalar[DTYPE](0))
    var rotabs = Array[Scalar[DTYPE], 9](fill=Scalar[DTYPE](0))
    comptime for i in range(3):
        comptime for j in range(3):
            var acc = Scalar[DTYPE](0)
            comptime for k in range(3):
                acc += mat1[3 * k + i] * mat2[3 * k + j]
            rot[3 * i + j] = acc
            rotabs[3 * i + j] = abs(acc)

    # ------------------------------ stage 1: separating-axis test

    # the separation tests decide contact against no contact, so they carry
    # rounding slack: without it a pair that genuinely overlaps by less than
    # the rounding error of its own support evaluation reads as separated
    var septol = margin + SEPEPS * (
        size1[0] + size1[1] + size1[2] + size2[0] + size2[1] + size2[2]
    )

    var sep_best = -MAXVAL
    var code = -1

    # face axes of box1
    comptime for i in range(3):
        var radius2_f = (
            rotabs[3 * i + 0] * size2[0]
            + rotabs[3 * i + 1] * size2[1]
            + rotabs[3 * i + 2] * size2[2]
        )
        var sep_f = abs(pos21[i]) - size1[i] - radius2_f
        if sep_f > septol:
            return -1
        if sep_f > sep_best:
            sep_best = sep_f
            code = i

    # face axes of box2
    comptime for j in range(3):
        var radius1_f = (
            rotabs[0 + j] * size1[0]
            + rotabs[3 + j] * size1[1]
            + rotabs[6 + j] * size1[2]
        )
        var sep_g = abs(pos12[j]) - size2[j] - radius1_f
        if sep_g > septol:
            return -1
        if sep_g > sep_best:
            sep_best = sep_g
            code = 3 + j
    var sep_face = sep_best
    var code_face = code

    # edge-cross axes: axis i of box1 crossed with axis j of box2
    comptime for i in range(3):
        comptime for j in range(3):
            var ax1 = -rot[3 * ((i + 2) % 3) + j]
            var ax2 = rot[3 * ((i + 1) % 3) + j]
            # nearly parallel edges: the cross product is cancellation noise;
            # the face normals cover the axis it converges to. (`not <` rather
            # than `>=`, so a NaN proceeds exactly as the `continue` form did.)
            var norm2 = ax1 * ax1 + ax2 * ax2
            if not (norm2 < PAREPS):
                var inv = Scalar[DTYPE](1) / sqrt(norm2)
                ax1 *= inv
                ax2 *= inv

                var radius1_e = (
                    size1[(i + 1) % 3] * abs(ax1) + size1[(i + 2) % 3] * abs(ax2)
                )

                var a2_1 = (
                    ax1 * rot[3 * ((i + 1) % 3) + (j + 1) % 3]
                    + ax2 * rot[3 * ((i + 2) % 3) + (j + 1) % 3]
                )
                var a2_2 = (
                    ax1 * rot[3 * ((i + 1) % 3) + (j + 2) % 3]
                    + ax2 * rot[3 * ((i + 2) % 3) + (j + 2) % 3]
                )
                var radius2_e = (
                    size2[(j + 1) % 3] * abs(a2_1) + size2[(j + 2) % 3] * abs(a2_2)
                )

                var sep_e = abs(
                    ax1 * pos21[(i + 1) % 3] + ax2 * pos21[(i + 2) % 3]
                ) - radius1_e - radius2_e
                if sep_e > septol:
                    return -1

                # an edge axis must beat the best face axis by a bias-scaled
                # amount: on exact ties the face manifold is strictly better
                if sep_e - EDGEBIAS * abs(sep_e) > sep_best and sep_e > sep_face:
                    sep_best = sep_e
                    code = 6 + 3 * i + j

    if code < 0:
        return -1  # cannot happen: some face axis always sets code

    # a winning edge axis nearly parallel to the best face axis (within ~8
    # degrees) duplicates it; the face is substituted unless the edge is better
    # by five percent of the face depth (ODE's classic fudge)
    if code >= 6:
        # the winning edge axis in box1's frame, as three scalars; component
        # `i` is 0 (the axis is perpendicular to box1's edge i)
        var sx0 = Scalar[DTYPE](0)
        var sx1 = Scalar[DTYPE](0)
        var sx2 = Scalar[DTYPE](0)
        comptime for i in range(3):
            comptime for j in range(3):
                if code == 6 + 3 * i + j:
                    var v1 = -rot[3 * ((i + 2) % 3) + j]
                    var v2 = rot[3 * ((i + 1) % 3) + j]
                    comptime if (i + 1) % 3 == 0:
                        sx0 = v1
                    elif (i + 1) % 3 == 1:
                        sx1 = v1
                    else:
                        sx2 = v1
                    comptime if (i + 2) % 3 == 0:
                        sx0 = v2
                    elif (i + 2) % 3 == 1:
                        sx1 = v2
                    else:
                        sx2 = v2
        var an = sqrt(sx0 * sx0 + sx1 * sx1 + sx2 * sx2)
        if an > MINVAL:
            sx0 /= an
            sx1 /= an
            sx2 /= an
        var face_dot = Scalar[DTYPE](0)
        comptime for cf in range(6):
            if code_face == cf:
                comptime if cf < 3:
                    face_dot = abs(_sel3[DTYPE](cf, sx0, sx1, sx2))
                else:
                    face_dot = abs(
                        sx0 * rot[0 + cf - 3]
                        + sx1 * rot[3 + cf - 3]
                        + sx2 * rot[6 + cf - 3]
                    )
        if (
            face_dot > Scalar[DTYPE](0.99)
            and sep_best < sep_face + Scalar[DTYPE](0.05) * abs(sep_face) + MINVAL
        ):
            code = code_face
            # (the reference also resets sep_best here; nothing below reads it)

    # ------------------------------ stage 2a: edge-edge contact
    if code >= 6:
        comptime for i in range(3):
            comptime for j in range(3):
                if code == 6 + 3 * i + j:
                    if not _bb_edge_contact[DTYPE, i, j](
                        rot, size1, size2, pos21, mat1, a_x, a_y, a_z, septol,
                        n_out, dist_out, pos_out, normal_out,
                    ):
                        return -1
        return code

    # ------------------------------ stage 2b: face contact
    comptime for cf in range(6):
        if code == cf:
            if not _bb_face_contact[DTYPE, cf](
                rot, size1, size2, pos21, pos12, mat1, mat2,
                a_x, a_y, a_z, b_x, b_y, b_z, margin,
                n_out, dist_out, pos_out, normal_out,
            ):
                return -1
    return code


@always_inline
def cylinder_capsule[
    DTYPE: DType
](
    # Cylinder
    cyl_x: Scalar[DTYPE], cyl_y: Scalar[DTYPE], cyl_z: Scalar[DTYPE],
    cyl_qx: Scalar[DTYPE], cyl_qy: Scalar[DTYPE], cyl_qz: Scalar[DTYPE], cyl_qw: Scalar[DTYPE],
    cyl_hl: Scalar[DTYPE],
    cyl_r: Scalar[DTYPE],
    # Capsule
    cap_x: Scalar[DTYPE], cap_y: Scalar[DTYPE], cap_z: Scalar[DTYPE],
    cap_qx: Scalar[DTYPE], cap_qy: Scalar[DTYPE], cap_qz: Scalar[DTYPE], cap_qw: Scalar[DTYPE],
    cap_hl: Scalar[DTYPE],
    cap_r: Scalar[DTYPE],
) -> Tuple[
    Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE],
    Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE],
]:
    """Cylinder-capsule collision.

    Reduces to closest points between two line segments (cylinder axis
    and capsule axis), then handles the cylinder's flat cap vs capsule's
    spherical cap geometry.
    """
    # Cylinder axis in world frame
    var ca = rotate_vector_by_quat(Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](1),
        cyl_qx, cyl_qy, cyl_qz, cyl_qw)
    # Capsule axis in world frame
    var pa = rotate_vector_by_quat(Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](1),
        cap_qx, cap_qy, cap_qz, cap_qw)

    # Line segments: cylinder from (center - hl*axis) to (center + hl*axis)
    var c_p1x = cyl_x - cyl_hl * ca[0]
    var c_p1y = cyl_y - cyl_hl * ca[1]
    var c_p1z = cyl_z - cyl_hl * ca[2]
    var c_dx = Scalar[DTYPE](2) * cyl_hl * ca[0]
    var c_dy = Scalar[DTYPE](2) * cyl_hl * ca[1]
    var c_dz = Scalar[DTYPE](2) * cyl_hl * ca[2]

    var p_p1x = cap_x - cap_hl * pa[0]
    var p_p1y = cap_y - cap_hl * pa[1]
    var p_p1z = cap_z - cap_hl * pa[2]
    var p_dx = Scalar[DTYPE](2) * cap_hl * pa[0]
    var p_dy = Scalar[DTYPE](2) * cap_hl * pa[1]
    var p_dz = Scalar[DTYPE](2) * cap_hl * pa[2]

    var cp = _closest_points_line_segments[DTYPE](
        c_p1x, c_p1y, c_p1z, c_dx, c_dy, c_dz,
        p_p1x, p_p1y, p_p1z, p_dx, p_dy, p_dz)

    # Closest point on cylinder axis, closest point on capsule axis
    var q1x = cp[0]
    var q1y = cp[1]
    var q1z = cp[2]
    var q2x = cp[3]
    var q2y = cp[4]
    var q2z = cp[5]

    # Vector between closest axis points
    var dx = q2x - q1x
    var dy = q2y - q1y
    var dz = q2z - q1z
    var d = sqrt(dx * dx + dy * dy + dz * dz)

    var nx: Scalar[DTYPE]
    var ny: Scalar[DTYPE]
    var nz: Scalar[DTYPE]
    if d > Scalar[DTYPE](1e-10):
        nx = dx / d
        ny = dy / d
        nz = dz / d
    else:
        # Axes overlap — use perpendicular to cylinder axis
        var perp = rotate_vector_by_quat(Scalar[DTYPE](1), Scalar[DTYPE](0), Scalar[DTYPE](0),
            cyl_qx, cyl_qy, cyl_qz, cyl_qw)
        nx = perp[0]
        ny = perp[1]
        nz = perp[2]

    # Distance: axis-axis distance minus radii
    var dist = d - cyl_r - cap_r

    # Contact point
    var contact_x = q1x + nx * (cyl_r + dist * Scalar[DTYPE](0.5))
    var contact_y = q1y + ny * (cyl_r + dist * Scalar[DTYPE](0.5))
    var contact_z = q1z + nz * (cyl_r + dist * Scalar[DTYPE](0.5))

    return (dist, contact_x, contact_y, contact_z, nx, ny, nz)


@always_inline
def cylinder_cylinder[
    DTYPE: DType
](
    # Cylinder A
    a_x: Scalar[DTYPE], a_y: Scalar[DTYPE], a_z: Scalar[DTYPE],
    a_qx: Scalar[DTYPE], a_qy: Scalar[DTYPE], a_qz: Scalar[DTYPE], a_qw: Scalar[DTYPE],
    a_hl: Scalar[DTYPE],
    a_r: Scalar[DTYPE],
    # Cylinder B
    b_x: Scalar[DTYPE], b_y: Scalar[DTYPE], b_z: Scalar[DTYPE],
    b_qx: Scalar[DTYPE], b_qy: Scalar[DTYPE], b_qz: Scalar[DTYPE], b_qw: Scalar[DTYPE],
    b_hl: Scalar[DTYPE],
    b_r: Scalar[DTYPE],
) -> Tuple[
    Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE],
    Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE],
]:
    """Cylinder-cylinder collision via axis-axis closest points.

    Treats cylinders as capped line segments with radius, similar to
    capsule-capsule but without hemispherical caps.
    """
    var aa = rotate_vector_by_quat(Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](1),
        a_qx, a_qy, a_qz, a_qw)
    var ba = rotate_vector_by_quat(Scalar[DTYPE](0), Scalar[DTYPE](0), Scalar[DTYPE](1),
        b_qx, b_qy, b_qz, b_qw)

    var a_p1x = a_x - a_hl * aa[0]
    var a_p1y = a_y - a_hl * aa[1]
    var a_p1z = a_z - a_hl * aa[2]
    var a_dx = Scalar[DTYPE](2) * a_hl * aa[0]
    var a_dy = Scalar[DTYPE](2) * a_hl * aa[1]
    var a_dz = Scalar[DTYPE](2) * a_hl * aa[2]

    var b_p1x = b_x - b_hl * ba[0]
    var b_p1y = b_y - b_hl * ba[1]
    var b_p1z = b_z - b_hl * ba[2]
    var b_dx = Scalar[DTYPE](2) * b_hl * ba[0]
    var b_dy = Scalar[DTYPE](2) * b_hl * ba[1]
    var b_dz = Scalar[DTYPE](2) * b_hl * ba[2]

    var cp = _closest_points_line_segments[DTYPE](
        a_p1x, a_p1y, a_p1z, a_dx, a_dy, a_dz,
        b_p1x, b_p1y, b_p1z, b_dx, b_dy, b_dz)

    var q1x = cp[0]
    var q1y = cp[1]
    var q1z = cp[2]
    var q2x = cp[3]
    var q2y = cp[4]
    var q2z = cp[5]

    var dx = q2x - q1x
    var dy = q2y - q1y
    var dz = q2z - q1z
    var d = sqrt(dx * dx + dy * dy + dz * dz)

    var nx: Scalar[DTYPE]
    var ny: Scalar[DTYPE]
    var nz: Scalar[DTYPE]
    if d > Scalar[DTYPE](1e-10):
        nx = dx / d
        ny = dy / d
        nz = dz / d
    else:
        var cr_x = aa[1] * ba[2] - aa[2] * ba[1]
        var cr_y = aa[2] * ba[0] - aa[0] * ba[2]
        var cr_z = aa[0] * ba[1] - aa[1] * ba[0]
        var cr_len = sqrt(cr_x * cr_x + cr_y * cr_y + cr_z * cr_z)
        if cr_len > Scalar[DTYPE](1e-10):
            nx = cr_x / cr_len
            ny = cr_y / cr_len
            nz = cr_z / cr_len
        else:
            var perp = rotate_vector_by_quat(Scalar[DTYPE](1), Scalar[DTYPE](0), Scalar[DTYPE](0),
                a_qx, a_qy, a_qz, a_qw)
            nx = perp[0]
            ny = perp[1]
            nz = perp[2]

    var dist = d - a_r - b_r
    var contact_x = q1x + nx * (a_r + dist * Scalar[DTYPE](0.5))
    var contact_y = q1y + ny * (a_r + dist * Scalar[DTYPE](0.5))
    var contact_z = q1z + nz * (a_r + dist * Scalar[DTYPE](0.5))

    return (dist, contact_x, contact_y, contact_z, nx, ny, nz)


@always_inline
def cylinder_box[
    DTYPE: DType
](
    # Cylinder
    cyl_x: Scalar[DTYPE], cyl_y: Scalar[DTYPE], cyl_z: Scalar[DTYPE],
    cyl_qx: Scalar[DTYPE], cyl_qy: Scalar[DTYPE], cyl_qz: Scalar[DTYPE], cyl_qw: Scalar[DTYPE],
    cyl_hl: Scalar[DTYPE],
    cyl_r: Scalar[DTYPE],
    # Box
    b_x: Scalar[DTYPE], b_y: Scalar[DTYPE], b_z: Scalar[DTYPE],
    b_qx: Scalar[DTYPE], b_qy: Scalar[DTYPE], b_qz: Scalar[DTYPE], b_qw: Scalar[DTYPE],
    hx: Scalar[DTYPE], hy: Scalar[DTYPE], hz: Scalar[DTYPE],
) -> Tuple[
    Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE],
    Scalar[DTYPE], Scalar[DTYPE], Scalar[DTYPE],
]:
    """Cylinder-box collision.

    Reduces to capsule-box collision (treats cylinder as capsule with same
    radius and half-length). This is a conservative approximation — the
    hemispherical caps of the virtual capsule extend slightly beyond the
    cylinder's flat caps, but the error is negligible for collision detection
    since the flat cap region is small relative to the cylinder body.

    For exact cylinder-box, a full SAT or GJK approach would be needed,
    but capsule approximation matches MuJoCo's practical behavior for
    typical robot geometries.

    Returns the normal pointing from the CYLINDER to the BOX — first operand
    to second, the convention every primitive in this file follows.

    ⚠ The delegation below SWAPS the operands (`box_capsule` takes the box
    first), so its normal comes back pointing box -> cylinder and has to be
    negated. It was not, so this primitive returned the exact opposite of what
    its own signature promises. Silent until 2026-08-01: no gate exercised a
    cylinder-box pair against MuJoCo, and the two call sites in the narrow
    phase BOTH consumed it, so they were consistently wrong with each other
    and only a MuJoCo comparison could see it —
    `tests/physics3d/test_narrow_phase_pairs.mojo` measured a direction error
    of 2.0 on a unit vector, i.e. a full reversal, on its first run.
    """
    # Treat cylinder as capsule → reuse box_capsule
    var r = box_capsule[DTYPE](
        b_x, b_y, b_z,
        b_qx, b_qy, b_qz, b_qw,
        hx, hy, hz,
        cyl_x, cyl_y, cyl_z,
        cyl_qx, cyl_qy, cyl_qz, cyl_qw,
        cyl_hl,
        cyl_r,
    )
    # dist and the contact point are direction-free; only the normal flips.
    return (r[0], r[1], r[2], r[3], -r[4], -r[5], -r[6])
