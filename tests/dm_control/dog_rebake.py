"""Re-bake the `<inertial>` elements of the four dog XMLs from the running MuJoCo.

    pixi run python tests/dm_control/dog_rebake.py            # report only
    pixi run python tests/dm_control/dog_rebake.py --write    # rewrite the files

`noeira/envs/dm_control/assets/dog_*.xml` carry no meshes: every body states
the mass and inertia MuJoCo derives from dog.xml's 162 STL meshes (the bake,
`dog_ref.bake_xml`). Those numbers are MuJoCo's, so they belong to a release.
MuJoCo 3.14 stopped the eigendecomposition of a MESH's inertia at 1e-7 relative
("vertices are float32"), which leaves the small principal moments of an
elongated bone 1e-4 away from where 3.13 put them, and the bake of 3.12 no
longer compiled to the reference model: `test_dog_vs_dm_control` layer 1 failed
on `body_iquat`, `body_inertia` and everything computed from them
(`*_invweight0`, the `springdamper` stiffness and damping, `dof_M0`).

Run this when the reference runtime moves (`pixi.toml`), then
`test_dog_vs_dm_control` and `test_dog_fetch_vs_dm_control`. It rewrites ONLY
the `<inertial>` elements, in document order, from the unbaked reference model;
everything else in the files is left byte for byte.
"""

import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
_ASSETS = os.path.join(_REPO, 'noeira', 'envs', 'dm_control', 'assets')

# file stem, floor half-extent, remove_ball — `dog.py::make_model`'s arguments
FILES = (
    ('dog_stand_walk', 15, True),
    ('dog_trot', 45, True),
    ('dog_run', 135, True),
    ('dog_fetch', 10, False),
)

_TAG = re.compile(r'<inertial [^>]*/>')


def rebake(stem, floor_size, remove_ball, write):
    sys.path.insert(0, _HERE)
    import dog_ref
    m = dog_ref.raw_model(floor_size, remove_ball)
    path = os.path.join(_ASSETS, stem + '.xml')
    with open(path) as f:
        text = f.read()
    tags = list(_TAG.finditer(text))
    if len(tags) != m.nbody - 1:
        raise AssertionError('%s: %d <inertial> for %d bodies'
                             % (stem, len(tags), m.nbody - 1))
    fmt = dog_ref._fmt
    out, last, changed = [], 0, 0
    for b, t in enumerate(tags, start=1):
        new = '<inertial pos="%s" quat="%s" mass="%s" diaginertia="%s" />' % (
            ' '.join(fmt(v) for v in m.body_ipos[b]),
            ' '.join(fmt(v) for v in m.body_iquat[b]),
            fmt(m.body_mass[b]),
            ' '.join(fmt(v) for v in m.body_inertia[b]))
        changed += new != t.group()
        out.append(text[last:t.start()])
        out.append(new)
        last = t.end()
    out.append(text[last:])
    if write and changed:
        with open(path, 'w') as f:
            f.write(''.join(out))
    return changed, len(tags)


if __name__ == '__main__':
    import mujoco
    write = '--write' in sys.argv[1:]
    print('MuJoCo %s%s' % (mujoco.__version__, '' if write else '  (report only)'))
    for stem, floor_size, remove_ball in FILES:
        changed, n = rebake(stem, floor_size, remove_ball, write)
        print('  %-16s %d of %d <inertial> %s' % (
            stem, changed, n, 'rewritten' if write else 'differ'))
