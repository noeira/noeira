"""Flex: MuJoCo's deformable bodies. Today, on the host: the passive force
of an interpolated volume flex (`<flexcomp dof="trilinear">` and
`"quadratic"`), its vertices from its nodes, the writer that feeds that
force to a step (`apply_flex_passive`), and its contacts in a step
(`FlexWorld`): with a plane (its vertices), with a sphere or a capsule (its
tetrahedra, in closed form) and with a box, a cylinder or an ellipsoid (its
tetrahedra as convex objects).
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
from .world import FlexBody, FlexWorld, ShellBody
from .shell import FlexShell, shell_edges, shell_passive, shell_stiffness
from .tri import sphere_triangle, box_triangle, capsule_triangle
from .elem import (
    capsule_tetrahedron,
    tri_weights,
    simplex_weights4,
    flex_point_weights,
    flex_elem_weights,
)
from .convex import ConvexScratch, convex_tetrahedron, convex_elem_supported
from .metric import flex_stiffness_modes, flex_metric_rows, flex_metric_rows_sparse
from .loader import add_flexes
