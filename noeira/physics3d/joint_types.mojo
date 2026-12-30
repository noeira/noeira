"""Joint type definitions for MuJoCo-style Generalized Coordinates engine.

Joint types define how DOFs are added to the kinematic chain:
- FREE: 7 qpos (3 pos + 4 quat), 6 qvel (3 lin + 3 ang) - free floating body
- BALL: 4 qpos (quaternion), 3 qvel (angular) - ball-and-socket
- SLIDE: 1 qpos (position along axis), 1 qvel - prismatic
- HINGE: 1 qpos (angle around axis), 1 qvel - revolute

Reference: MuJoCo joint types (mjJNT_FREE, mjJNT_BALL, mjJNT_SLIDE, mjJNT_HINGE)
"""

from std.math import sqrt

# =============================================================================
# Joint Type Constants
# =============================================================================

comptime JNT_FREE: Int = 0  # Free floating (7 qpos, 6 qvel)
comptime JNT_BALL: Int = 1  # Ball-and-socket (4 qpos, 3 qvel)
comptime JNT_SLIDE: Int = 2  # Prismatic (1 qpos, 1 qvel)
comptime JNT_HINGE: Int = 3  # Revolute (1 qpos, 1 qvel)

# DOF sizes for each joint type
comptime FREE_QPOS_SIZE: Int = 7  # 3 position + 4 quaternion
comptime FREE_QVEL_SIZE: Int = 6  # 3 linear + 3 angular
comptime BALL_QPOS_SIZE: Int = 4  # quaternion
comptime BALL_QVEL_SIZE: Int = 3  # angular velocity
comptime SLIDE_QPOS_SIZE: Int = 1  # position along axis
comptime SLIDE_QVEL_SIZE: Int = 1  # velocity along axis
comptime HINGE_QPOS_SIZE: Int = 1  # angle
comptime HINGE_QVEL_SIZE: Int = 1  # angular velocity


@always_inline
def joint_ndof(jtype: Int) -> Int:
    """The dofs of a joint of this type."""
    if jtype == JNT_FREE:
        return FREE_QVEL_SIZE
    if jtype == JNT_BALL:
        return BALL_QVEL_SIZE
    return 1


# =============================================================================
# JointDef - Static Joint Definition
# =============================================================================


@fieldwise_init
struct JointDef[DTYPE: DType](ImplicitlyCopyable, Movable):
    """Static joint definition for generalized coordinates engine.

    Each joint specifies:
    - Type (FREE, BALL, SLIDE, HINGE)
    - Which body it belongs to
    - Address in qpos/qvel arrays
    - Anchor position in parent body frame
    - Axis direction (for HINGE/SLIDE)
    - Torque/force limits
    """

    var jnt_type: Int  # JNT_FREE, JNT_BALL, JNT_SLIDE, JNT_HINGE
    var body_id: Int  # Body this joint belongs to
    var qpos_adr: Int  # Start index in qpos array
    var dof_adr: Int  # Start index in qvel array (dof = degree of freedom)

    # Joint anchor in parent body frame (or world if body has no parent)
    var pos_x: Scalar[Self.DTYPE]
    var pos_y: Scalar[Self.DTYPE]
    var pos_z: Scalar[Self.DTYPE]

    # Joint axis (for HINGE/SLIDE, ignored for FREE/BALL)
    var axis_x: Scalar[Self.DTYPE]
    var axis_y: Scalar[Self.DTYPE]
    var axis_z: Scalar[Self.DTYPE]

    # Torque/force limit
    var tau_limit: Scalar[Self.DTYPE]

    # Position range limits (for HINGE: radians, for SLIDE: meters)
    # Use -inf/+inf for unlimited (default)
    var range_min: Scalar[Self.DTYPE]
    var range_max: Scalar[Self.DTYPE]

    # Armature (rotor inertia) - added to mass matrix diagonal for regularization
    # MuJoCo: M[i,i] += armature[i]. Stabilizes the mass matrix for LDL solve.
    var armature: Scalar[Self.DTYPE]

    # Joint damping - passive velocity-dependent force: f_damping = -damping * qvel
    # MuJoCo: qfrc_passive[i] = -damping[i] * qvel[i]. Dissipates energy.
    var damping: Scalar[Self.DTYPE]

    # Joint stiffness - passive position-dependent force: f_spring = -stiffness * (qpos - ref)
    # MuJoCo: qfrc_passive[i] += -stiffness[i] * (qpos[i] - springref[i]). Restoring spring.
    var stiffness: Scalar[Self.DTYPE]

    # Spring reference position - rest position for stiffness spring
    # MuJoCo: springref[i]. Default 0.0 (spring pulls toward zero).
    var springref: Scalar[Self.DTYPE]

    # Dry friction loss - velocity-independent friction torque opposing motion
    # MuJoCo: qfrc_passive[i] += -frictionloss[i] * sign(qvel[i]). Coulomb friction.
    var frictionloss: Scalar[Self.DTYPE]

    @staticmethod
    def empty() -> Self:
        """Create an empty/default joint definition."""
        return Self(
            jnt_type=JNT_HINGE,
            body_id=0,
            qpos_adr=0,
            dof_adr=0,
            pos_x=Scalar[Self.DTYPE](0),
            pos_y=Scalar[Self.DTYPE](0),
            pos_z=Scalar[Self.DTYPE](0),
            axis_x=Scalar[Self.DTYPE](0),
            axis_y=Scalar[Self.DTYPE](1),
            axis_z=Scalar[Self.DTYPE](0),
            tau_limit=Scalar[Self.DTYPE](1000.0),
            range_min=Scalar[Self.DTYPE](-1e10),  # Effectively unlimited
            range_max=Scalar[Self.DTYPE](1e10),  # Effectively unlimited
            armature=Scalar[Self.DTYPE](0),
            damping=Scalar[Self.DTYPE](0),
            stiffness=Scalar[Self.DTYPE](0),
            springref=Scalar[Self.DTYPE](0),
            frictionloss=Scalar[Self.DTYPE](0),
        )

    @staticmethod
    def create_hinge(
        body_id: Int,
        qpos_adr: Int,
        dof_adr: Int,
        pos: Tuple[Scalar[Self.DTYPE], Scalar[Self.DTYPE], Scalar[Self.DTYPE]],
        axis: Tuple[Scalar[Self.DTYPE], Scalar[Self.DTYPE], Scalar[Self.DTYPE]],
        tau_limit: Scalar[Self.DTYPE] = 1000.0,
        range_min: Scalar[Self.DTYPE] = -1e10,
        range_max: Scalar[Self.DTYPE] = 1e10,
        armature: Scalar[Self.DTYPE] = 0.0,
        damping: Scalar[Self.DTYPE] = 0.0,
        stiffness: Scalar[Self.DTYPE] = 0.0,
        springref: Scalar[Self.DTYPE] = 0.0,
        frictionloss: Scalar[Self.DTYPE] = 0.0,
    ) -> Self:
        """Create a hinge (revolute) joint.

        Args:
            body_id: Index of the body this joint is attached to.
            qpos_adr: Start index in qpos array.
            dof_adr: Start index in qvel array.
            pos: Joint anchor position in parent frame.
            axis: Rotation axis (will be normalized).
            tau_limit: Maximum torque magnitude.
            range_min: Minimum angle in radians (default: unlimited).
            range_max: Maximum angle in radians (default: unlimited).
            armature: Armature (default: 0.0).
            damping: Damping (default: 0.0).
            stiffness: Stiffness (default: 0.0).
            springref: Spring reference (default: 0.0).
            frictionloss: Friction loss (default: 0.0).

        Returns:
            JointDef configured as a hinge joint.
        """
        # Normalize axis
        var ax = axis[0]
        var ay = axis[1]
        var az = axis[2]
        var length = sqrt(ax * ax + ay * ay + az * az)
        if length > Scalar[Self.DTYPE](1e-10):
            ax = ax / length
            ay = ay / length
            az = az / length

        return Self(
            jnt_type=JNT_HINGE,
            body_id=body_id,
            qpos_adr=qpos_adr,
            dof_adr=dof_adr,
            pos_x=pos[0],
            pos_y=pos[1],
            pos_z=pos[2],
            axis_x=ax,
            axis_y=ay,
            axis_z=az,
            tau_limit=tau_limit,
            range_min=range_min,
            range_max=range_max,
            armature=armature,
            damping=damping,
            stiffness=stiffness,
            springref=springref,
            frictionloss=frictionloss,
        )

    @staticmethod
    def create_slide(
        body_id: Int,
        qpos_adr: Int,
        dof_adr: Int,
        pos: Tuple[Scalar[Self.DTYPE], Scalar[Self.DTYPE], Scalar[Self.DTYPE]],
        axis: Tuple[Scalar[Self.DTYPE], Scalar[Self.DTYPE], Scalar[Self.DTYPE]],
        force_limit: Scalar[Self.DTYPE] = 1000.0,
        range_min: Scalar[Self.DTYPE] = -1e10,
        range_max: Scalar[Self.DTYPE] = 1e10,
        armature: Scalar[Self.DTYPE] = 0.0,
        damping: Scalar[Self.DTYPE] = 0.0,
        stiffness: Scalar[Self.DTYPE] = 0.0,
        springref: Scalar[Self.DTYPE] = 0.0,
        frictionloss: Scalar[Self.DTYPE] = 0.0,
    ) -> Self:
        """Create a slide (prismatic) joint.

        Args:
            body_id: Index of the body this joint is attached to.
            qpos_adr: Start index in qpos array.
            dof_adr: Start index in qvel array.
            pos: Joint anchor position in parent frame.
            axis: Slide axis (will be normalized).
            force_limit: Maximum force magnitude.
            range_min: Minimum position in meters (default: unlimited).
            range_max: Maximum position in meters (default: unlimited).
            armature: Armature (default: 0.0).
            damping: Damping (default: 0.0).
            stiffness: Stiffness (default: 0.0).
            springref: Spring reference (default: 0.0).
            frictionloss: Friction loss (default: 0.0).

        Returns:
            JointDef configured as a slide joint.
        """
        # Normalize axis
        var ax = axis[0]
        var ay = axis[1]
        var az = axis[2]
        var length = sqrt(ax * ax + ay * ay + az * az)
        if length > Scalar[Self.DTYPE](1e-10):
            ax = ax / length
            ay = ay / length
            az = az / length

        return Self(
            jnt_type=JNT_SLIDE,
            body_id=body_id,
            qpos_adr=qpos_adr,
            dof_adr=dof_adr,
            pos_x=pos[0],
            pos_y=pos[1],
            pos_z=pos[2],
            axis_x=ax,
            axis_y=ay,
            axis_z=az,
            tau_limit=force_limit,
            range_min=range_min,
            range_max=range_max,
            armature=armature,
            damping=damping,
            stiffness=stiffness,
            springref=springref,
            frictionloss=frictionloss,
        )

    @staticmethod
    def create_ball(
        body_id: Int,
        qpos_adr: Int,
        dof_adr: Int,
        pos: Tuple[Scalar[Self.DTYPE], Scalar[Self.DTYPE], Scalar[Self.DTYPE]],
        tau_limit: Scalar[Self.DTYPE] = 1000.0,
    ) -> Self:
        """Create a ball (spherical) joint.

        Args:
            body_id: Index of the body this joint is attached to.
            qpos_adr: Start index in qpos array.
            dof_adr: Start index in qvel array.
            pos: Joint anchor position in parent frame.
            tau_limit: Maximum torque magnitude.

        Returns:
            JointDef configured as a ball joint.

        Note: Ball joints don't have simple range limits (would need cone constraints).
        """
        return Self(
            jnt_type=JNT_BALL,
            body_id=body_id,
            qpos_adr=qpos_adr,
            dof_adr=dof_adr,
            pos_x=pos[0],
            pos_y=pos[1],
            pos_z=pos[2],
            axis_x=Scalar[Self.DTYPE](0),
            axis_y=Scalar[Self.DTYPE](0),
            axis_z=Scalar[Self.DTYPE](1),
            tau_limit=tau_limit,
            range_min=Scalar[Self.DTYPE](-1e10),  # Not used for ball joints
            range_max=Scalar[Self.DTYPE](1e10),
            armature=Scalar[Self.DTYPE](0),
            damping=Scalar[Self.DTYPE](0),
            stiffness=Scalar[Self.DTYPE](0),
            springref=Scalar[Self.DTYPE](0),
            frictionloss=Scalar[Self.DTYPE](0),
        )

    @staticmethod
    def create_free(
        body_id: Int,
        qpos_adr: Int,
        dof_adr: Int,
    ) -> Self:
        """Create a free joint (6 DOF).

        Args:
            body_id: Index of the body this joint is attached to.
            qpos_adr: Start index in qpos array.
            dof_adr: Start index in qvel array.

        Returns:
            JointDef configured as a free joint.

        Note: Free joints don't have range limits.
        """
        return Self(
            jnt_type=JNT_FREE,
            body_id=body_id,
            qpos_adr=qpos_adr,
            dof_adr=dof_adr,
            pos_x=Scalar[Self.DTYPE](0),
            pos_y=Scalar[Self.DTYPE](0),
            pos_z=Scalar[Self.DTYPE](0),
            axis_x=Scalar[Self.DTYPE](0),
            axis_y=Scalar[Self.DTYPE](0),
            axis_z=Scalar[Self.DTYPE](1),
            tau_limit=Scalar[Self.DTYPE](0),  # No limit for free joint
            range_min=Scalar[Self.DTYPE](-1e10),  # Not used for free joints
            range_max=Scalar[Self.DTYPE](1e10),
            armature=Scalar[Self.DTYPE](0),
            damping=Scalar[Self.DTYPE](0),
            stiffness=Scalar[Self.DTYPE](0),
            springref=Scalar[Self.DTYPE](0),
            frictionloss=Scalar[Self.DTYPE](0),
        )

    def qpos_size(self) -> Int:
        """Get the number of qpos elements for this joint type."""
        if self.jnt_type == JNT_FREE:
            return FREE_QPOS_SIZE
        elif self.jnt_type == JNT_BALL:
            return BALL_QPOS_SIZE
        elif self.jnt_type == JNT_SLIDE:
            return SLIDE_QPOS_SIZE
        else:  # JNT_HINGE
            return HINGE_QPOS_SIZE

    def qvel_size(self) -> Int:
        """Get the number of qvel elements for this joint type."""
        if self.jnt_type == JNT_FREE:
            return FREE_QVEL_SIZE
        elif self.jnt_type == JNT_BALL:
            return BALL_QVEL_SIZE
        elif self.jnt_type == JNT_SLIDE:
            return SLIDE_QVEL_SIZE
        else:  # JNT_HINGE
            return HINGE_QVEL_SIZE


# =============================================================================
# Helper Functions
# =============================================================================


def get_joint_qpos_size(jnt_type: Int) -> Int:
    """Get qpos size for a joint type."""
    if jnt_type == JNT_FREE:
        return FREE_QPOS_SIZE
    elif jnt_type == JNT_BALL:
        return BALL_QPOS_SIZE
    elif jnt_type == JNT_SLIDE:
        return SLIDE_QPOS_SIZE
    else:  # JNT_HINGE
        return HINGE_QPOS_SIZE


def get_joint_qvel_size(jnt_type: Int) -> Int:
    """Get qvel size for a joint type."""
    if jnt_type == JNT_FREE:
        return FREE_QVEL_SIZE
    elif jnt_type == JNT_BALL:
        return BALL_QVEL_SIZE
    elif jnt_type == JNT_SLIDE:
        return SLIDE_QVEL_SIZE
    else:  # JNT_HINGE
        return HINGE_QVEL_SIZE
