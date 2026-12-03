"""MuJoCo 4.0.1's per-step metric factor (`effChol`, `engine_metric.c`),
read back from `d.efm_L`, where MuJoCo packs it: a header (1 when the
factor is full-rank), then the analysis as int32 (nL, perm, L_rownnz,
L_rowadr, L_colind, BT_adr, BT_row, BT_off; `effPackLayout`), padded to
whole doubles, then the factor's values (`effCholStepValues`).

`decode(m, d)` returns a dict of plain lists: `status`, `nb`, `nL`,
`perm` (vertex k -> position), `rownnz`, `rowadr`, `colind`, `btadr`,
`btrow`, `btoff`, `L`, `dofid` (vertex k's first dof), and `order`
(`m.efmC_perm`: position -> first dof, MuJoCo's compile-time order)."""
import numpy as np


def decode(m, d):
    E = np.array(d.efm_L)
    nb = int(d.nefmdof)
    A = E[1:].view(np.int32)
    nL = int(A[0])
    n = 3 * nb
    p = 1
    out = {'status': float(E[0]), 'nb': nb, 'nL': nL}
    for name, size in (('perm', nb), ('rownnz', n), ('rowadr', n), ('colind', nL),
                       ('btadr', nb + 1)):
        out[name] = [int(x) for x in A[p:p + size]]
        p += size
    nblk = (nL - 6 * nb) // 9
    for name in ('btrow', 'btoff'):
        out[name] = [int(x) for x in A[p:p + nblk]]
        p += nblk
    ints = 2 + 8 * nb + nL + 2 * nblk
    npack = (4 * ints + 7) // 8
    out['L'] = [float(x) for x in E[1 + npack:1 + npack + nL]]
    out['dofid'] = [int(x) for x in d.efm_dofid[:nb]]
    out['order'] = [int(x) for x in m.efmC_perm[:nb]]
    return out
