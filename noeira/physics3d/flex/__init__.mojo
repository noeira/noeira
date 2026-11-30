"""Flex: MuJoCo's deformable bodies. Today, on the host and not yet wired
into a step: the passive force of an interpolated volume flex
(`<flexcomp dof="trilinear">` and `"quadratic"`) and its vertices from its
nodes.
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
