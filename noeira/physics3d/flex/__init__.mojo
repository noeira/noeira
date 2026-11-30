"""Flex: MuJoCo's deformable bodies. Today, on the host: the passive force
of an interpolated volume flex (`<flexcomp dof="trilinear">` and
`"quadratic"`), its vertices from its nodes, and the writer that feeds that
force to a step (`apply_flex_passive`).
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
