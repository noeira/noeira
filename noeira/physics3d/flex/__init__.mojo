"""Flex: MuJoCo's deformable bodies. Today, on the host: the passive force
of an interpolated volume flex (`<flexcomp dof="trilinear">` and
`"quadratic"`), its vertices from its nodes, the writer that feeds that
force to a step (`apply_flex_passive`), its contacts with a plane and the
solve of those (`FlexWorld`), and a sphere or a capsule against its
tetrahedra (called by nothing yet).
"""

from .interp import (
    FlexInterp,
    flex_interp_passive,
    flex_interp_vertices,
    flex_cell_lookup,
    flex_basis,
    flex_cell_rotation,
    mat2rot,
    quat_to_mat9,
    flex_phi,
    flex_dphi,
)
from .passive import FlexNodes, apply_flex_passive
from .collide import (
    FlexContact,
    plane_flex_contacts,
    reduce_flex_contacts,
    flex_vertex_weights,
    flex_contact_row,
    FLEX_MAXCONPAIR,
)
from .world import FlexBody, FlexWorld
from .elem import (
    capsule_tetrahedron,
    tri_weights,
    simplex_weights4,
    flex_point_weights,
    flex_elem_weights,
)
