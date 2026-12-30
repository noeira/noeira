"""The backward pass of a physics step: from cotangents of the state after it
to cotangents of the state before it and of the forces applied to it.

    spatial.mojo     six-number motion and force vectors
    smooth.mojo      the dynamics (RNE and the mass matrix) at fixed accelerations
    rows.mojo        joint limits; spheres and capsules, on a fixed plane or
                     on one another; a box on that plane or against one of
                     them
    integrate.mojo   the position update, quaternions included
    actuation.mojo   the actuators: from a force's cotangent to the control's
    records.mojo     the rows, from the model's and the contacts' records
    euler.mojo       `EulerVJP`: one Euler step, on the host
    euler_warp.mojo  `EulerVJPWarp`: the same on the device, a warp a world

A step solves `F(a; q, v, tau) = M a + c - tau - (rows) = 0` for the
acceleration. Its derivative needs no derivative matrix (implicit function
theorem): with `y` and `lam` from one or two solves with matrices the step
already has, the state's cotangents are the derivative of ONE scalar,

    psi = lam . F(a; q, v, tau) + y . M(q) (a_adv - a)

with `a`, `a_adv` (what the integrator applied), `lam` and `y` held fixed.

POSITIONS ARE DIFFERENTIATED IN THE DOFS' OWN DIRECTIONS (`nv` numbers, not
`nq`): a free or a ball joint's three rotations are a small turn about the
body's axes, `q * exp(d/2)`, as `mj_integratePos` takes them.
`integrate.qpos_to_tangent` and `tangent_to_qpos` convert.

Not differentiated yet: a contact of anything but a sphere, a capsule or a
box with another one or with a fixed plane; two boxes; condim 6, and 4 on the
pyramidal cone; dry friction, equalities, tendons, fluid. `EulerVJP` raises on
a model or a state that has them; a kernel cannot, so `EulerVJPWarp` raises on
the model and reports the state (`check`). On the device a model with a box
asks for the kernel built for it (`EulerVJPWarp[..., BOXES=True]`), and one
with the elliptic cone for its own (`ELLIPTIC=True`).

WHERE A ROW STARTS OR STOPS PUSHING the step has no derivative, nor where a
contact on the elliptic cone goes from sticking to slipping, nor where the
nearest point of a capsule reaches its end, nor within 0.006 degrees of two
capsules being parallel (one contact becomes two), nor where a contact goes
from a box's face to its edge or corner, or a capsule's point from one of
MuJoCo's rules to another (`records.capsule_box_slides`), nor, for a capsule
whose axis is in a box, where the shortest way out becomes another one; the
result is that of the side the step was on.
"""
