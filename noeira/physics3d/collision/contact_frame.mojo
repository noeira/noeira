"""The contact tangent frame — MuJoCo's `mju_makeFrame`, in ONE place.

`CONTACT_IDX_FRAME_T1_*` in the contact record is a **hint**, not a tangent.
One function writes it, the stamp a pair puts on every record it emitted
(`contact_detection._fill_pair_solparams`): the capsule's axis for a capsule
on a plane (so the tangent basis lines up with the geometry), and zero, which
reads as absent, for every other pair — capsule/capsule, capsule/sphere and
capsule/box included, despite the name "capsule narrow phase". (Until
2026-12-14 the plane/capsule emitters wrote it and every other emitter left
the words alone, so a record could carry what its slot's previous occupant
left; see the stamp's docstring.) Turning it into a tangent takes three
steps that the raw field has NOT had applied to it:

  * fall back to a default axis when the hint is absent (`|hint|^2 < 0.25`,
    MuJoCo's own test in `mju_makeFrame`, engine_util_spatial.c:538),
  * take its part across the normal — the capsule axis is not orthogonal to
    the contact normal in general,
  * normalize, with a second fallback for a hint parallel to the normal.

Reading the field directly gives an unnormalized, non-orthogonal vector, or
zero. That is exactly the bug this module was extracted to kill:
`dynamics/rne_post.mojo` and `gpu/cfrc_ext_gpu.mojo` both did it, so every
contact force they mapped back into world coordinates had the right normal
component (that one only needs `n`) and a garbage tangential one. It was
invisible on `qacc` — the solvers build their own frame correctly — and
surfaced only once quadruped asked for a force/torque SENSOR reading. Its
other consumer is Ant's `contact_cost`.

Three solver sites built this correctly but each from its own copy of the
same forty lines (`constraints/contact_solve.mojo` twice,
`solver/island_pgs_solve.mojo` once). They now all call this, so a frame
convention change lands everywhere at once or not at all.

THE DEFAULT AXIS IS MuJoCo'S: `(0,1,0)` unless `|n_y| >= 0.5`, in which case
`(0,0,1)` (`engine_util_spatial.c:517-525`). It used to be "the least-aligned
basis axis", which for a floor contact made our `t1` the world x-axis where
MuJoCo's is the world y-axis — a 90-degree rotation about the normal (task
#25, fixed 2026-08-03).

⚠ HOW VISIBLE THAT ROTATION IS DEPENDS ON THE CONE, and the easy answer is
wrong. Under ISOTROPIC friction:

  * ELLIPTIC — the cone's cross-section is a CIRCLE, invariant under ANY
    rotation about the normal. Nothing to see.
  * PYRAMIDAL — the cross-section is the SQUARE `|f_t1| <= mu*f_n`,
    `|f_t2| <= mu*f_n`, which is invariant under a 90-degree rotation and
    NOT under any other. So whether the old rule and MuJoCo's differ
    observably depends on the ANGLE between them, not merely on isotropy.

The two rules differ by exactly 90 degrees when the normal is axis-aligned —
every floor contact, which is why the standing quadruped's force/torque
sensors do not move — but by a general angle otherwise. Measured: for
`n = (0.3, 0.4, sqrt(.75))` the old rule projects `x` (least-aligned) and
MuJoCo projects `y` (`|n_y| < 0.5`), and those two projections are
**97.9 degrees** apart, against exactly 90 for `n = (0,0,1)`. A PYRAMIDAL
model with tilted contact normals therefore CAN see a real difference,
bounded by the pyramid's own approximation error to the circle. Do not
describe this fix as a pure relabeling.

What IS invariant regardless: the per-direction labels' only consumers
(`rne_post` / `cfrc_ext`) sum `t1` and `t2` back into a world-frame
resultant. And anisotropy cannot arise by accident — a geom pair's contact
friction is built as `[fri0, fri0, fri1, fri2, fri2]`
(`engine_collision_driver.c:1483-1487`), so slide1 == slide2 and
roll1 == roll2 identically, and only an explicit `<pair>` with a
five-component `friction=` can break that. There is no `<pair>` and no
`condim="6"` anywhere in `noeira/`.

`tests/physics3d/test_contact_frame_vs_mujoco.mojo` gates the whole function
against MuJoCo's own `contact.frame`, on live contacts, across both default
branches and the capsule-hint path.
"""

from std.math import sqrt


@always_inline
def tangent_eps2[DTYPE: DType]() -> Scalar[DTYPE]:
    """The squared sine under which MuJoCo takes two unit vectors as parallel:
    `mjMINVAL` squared in float64, 1e-12 in float32 (`mjUSESINGLE`)."""
    comptime if DTYPE == DType.float64:
        return Scalar[DTYPE](1e-30)
    else:
        return Scalar[DTYPE](1e-12)


@always_inline
def _default_axis[
    DTYPE: DType
](ny: Scalar[DTYPE]) -> Array[Scalar[DTYPE], 3]:
    """`mju_makeFrame`'s undefined-yaxis case, engine_util_spatial.c:517-525.

    `(0,1,0)` unless the normal is itself close to y, in which case `(0,0,1)`.
    MuJoCo spells the test `frame[1] < 0.5 && frame[1] > -0.5`, i.e. strictly
    inside ±0.5 keeps y — so exactly ±0.5 takes the z branch, and the
    comparison below is written to match that boundary rather than the more
    natural `abs(ny) < 0.5`.
    """
    var out = Array[Scalar[DTYPE], 3](fill=Scalar[DTYPE](0))
    if ny < Scalar[DTYPE](0.5) and ny > Scalar[DTYPE](-0.5):
        out[1] = Scalar[DTYPE](1)
    else:
        out[2] = Scalar[DTYPE](1)
    return out^


@always_inline
def contact_tangent_frame[
    DTYPE: DType
](
    nx: Scalar[DTYPE],
    ny: Scalar[DTYPE],
    nz: Scalar[DTYPE],
    hint_x_in: Scalar[DTYPE],
    hint_y_in: Scalar[DTYPE],
    hint_z_in: Scalar[DTYPE],
) -> Array[Scalar[DTYPE], 6]:
    """Orthonormal (t1, t2) for a contact normal, from a possibly-absent hint.

    Returns `[t1x, t1y, t1z, t2x, t2y, t2z]` with `t2 = n x t1`. The normal is
    assumed already normalized (every narrow phase writes it that way).
    """
    var hint_x = hint_x_in
    var hint_y = hint_y_in
    var hint_z = hint_z_in

    # No hint (non-capsule pair, or a stale slot): default axis.
    if hint_x * hint_x + hint_y * hint_y + hint_z * hint_z < Scalar[DTYPE](
        0.25
    ):
        var d = _default_axis[DTYPE](ny)
        hint_x = d[0]
        hint_y = d[1]
        hint_z = d[2]

    # `mju_makeFrame` since 4.1 (`ce23b6e70`): the tangent across the normal by
    # a double cross product, which keeps nothing along the normal to cancel;
    # and for a hint along the normal (a capsule standing on a plane) an axis
    # square to the normal, where 4.0 took (1, 0, 0) whatever the normal.
    var ax = ny * hint_z - nz * hint_y
    var ay = nz * hint_x - nx * hint_z
    var az = nx * hint_y - ny * hint_x
    var eps = tangent_eps2[DTYPE]()
    var out = Array[Scalar[DTYPE], 6](uninitialized=True)
    if ax * ax + ay * ay + az * az < eps:
        # t2 = n x (1,0,0), or n x (0,1,0) for a normal along x
        ax = 0
        ay = nz
        az = -ny
        var norm2 = ny * ny + nz * nz
        if norm2 < eps:
            ax = -nz
            ay = 0
            az = nx
            norm2 = nx * nx + nz * nz
        var inv = 1 / sqrt(norm2)
        ax *= inv
        ay *= inv
        az *= inv
        out[0] = ay * nz - az * ny
        out[1] = az * nx - ax * nz
        out[2] = ax * ny - ay * nx
        out[3] = ax
        out[4] = ay
        out[5] = az
    else:
        var t1x = ay * nz - az * ny
        var t1y = az * nx - ax * nz
        var t1z = ax * ny - ay * nx
        var inv = 1 / sqrt(t1x * t1x + t1y * t1y + t1z * t1z)
        t1x *= inv
        t1y *= inv
        t1z *= inv
        out[0] = t1x
        out[1] = t1y
        out[2] = t1z
        out[3] = ny * t1z - nz * t1y
        out[4] = nz * t1x - nx * t1z
        out[5] = nx * t1y - ny * t1x
    return out^
