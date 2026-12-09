"""The SO-101 picking a soft block: D0's rig (`d0_fold_ref.scene_xml`, the
arm with its box jaws on the desk) with a 3 cm trilinear block (one cell,
`<flexcomp dim="3" dof="trilinear">`) in place of the towel, and a pick
script: over the block, down, close, lift 5 cm, hold.

The jaws close along x; the grasp target sits 2.4 cm on the -x side of the
block's centre and 1.2 cm up, so that the fixed finger comes down beside
the block, not on it (D0's pinch point is a towel corner's). Swept in
MuJoCo (dx +-2.0/2.4 cm, z 1.2/1.8 cm): the -x side holds the block above
2 cm for the whole hold with no desk contact left; the +x side lands the
finger on top.

Used by `test_so101_soft_block_vs_mujoco.mojo`.
"""

import re

import mujoco
import numpy as np

import d0_fold_ref as d0r

BX, BS = 0.20, 0.03          # the block's centre x on the desk, its side
GRASP_DX, GRASP_Z = -0.024, 0.012
T_END = 4.5


def scene_xml(tolerance=1e-14, iterations=500, cone="elliptic", islands=False, count=(4, 4, 4), cellcount=(1, 1, 1)):
    """`count` vertices on each axis over the block's side, `cellcount`
    trilinear cells (the gate's block: 4 4 4, one cell)."""
    count, cellcount = tuple(count), tuple(cellcount)
    s = d0r.scene_xml(tolerance, iterations)
    sp = tuple(BS / (c - 1) for c in count)
    block = '''    <flexcomp name="block" type="grid" count="%d %d %d" spacing="%g %g %g" pos="%g 0 %g" dim="3" radius=".001"
              mass="0.02" dof="trilinear" cellcount="%d %d %d">
      <elasticity young="3e4" poisson="0.3" damping="0.002"/>
      <contact condim="3" solref="0.01 1" solimp=".95 .99 .0001" friction="0.6" selfcollide="none"/>
    </flexcomp>
''' % (count + sp + (BX, BS / 2 + 0.0015) + tuple(cellcount))
    s, k = re.subn(r'    <flexcomp name="towel".*?</flexcomp>\n', block, s, flags=re.S)
    assert k == 1
    if cone != "elliptic":
        old = 'cone="elliptic"'
        assert s.count(old) == 1
        s = s.replace(old, 'cone="%s"' % cone)
    if not islands:
        old = 'iterations="%d"/>' % iterations
        assert s.count(old) == 1
        s = s.replace(old, 'iterations="%d"><flag island="disable"/></option>' % iterations)
    return s


def targets(m, lift=0.05, jaw_open=0.9, jaw_closed=-0.3):
    """The pick's waypoints as joint targets (D0's IK)."""
    P0 = np.array([BX + GRASP_DX, 0, GRASP_Z])
    wp = [(0.0, P0 + (0, 0, 0.06), jaw_open), (0.4, P0 + (0, 0, 0.06), jaw_open), (1.2, P0, jaw_open),
          (1.4, P0, jaw_open), (2.2, P0, jaw_closed), (2.4, P0, jaw_closed), (3.2, P0 + (0, 0, lift), jaw_closed),
          (T_END, P0 + (0, 0, lift), jaw_closed)]
    dk = mujoco.MjData(m)
    q = np.array([0, -1.2, 1.2, 0.8, 0.0])
    qs = []
    for (t, P, jaw) in wp:
        gc, ap, c = d0r._pose(P, 0)
        q = d0r._ik(m, dk, gc, d0r._rot_target(ap, c), q)
        qs.append(np.concatenate([q, [jaw]]))
    return np.array([w[0] for w in wp]), np.array(qs)
