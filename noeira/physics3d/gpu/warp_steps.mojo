"""The switches of the one-warp kernels' newer forms, one a change.

Each changes how a world's work is laid out on its warp, not what is computed,
and each is OFF until an A/B on one card and its gate have both been read.
They are independent unless said otherwise, so that a build times one change,
or any set of them:

    mojo build -D WARP_CRBA=1 ...

| define           | change                                                   |
|------------------|----------------------------------------------------------|
| `WARP_CRBA`      | the mass matrix on one warp (`dynamics/warp_crba`)       |
| `WARP_MPACK`     | that kernel writes `M` as a packed lower triangle,       |
|                  | armature included, and the solves read it so (turns      |
|                  | `WARP_CRBA` on)                                          |
| `WARP_CHOL_BCAST`| the Cholesky keeps a lane's row in registers and sends   |
|                  | each finished column once (`dynamics/warp_chol`)         |
| `WARP_CON_ROWS`  | a contact's rows with its dofs across the lanes          |
| `WARP_HESS_SCHED`| the Hessian's pairs of dofs, a fixed column a lane       |
| `WARP_LS_REGS`   | the line search's rows in registers                      |

The last three are `solver/newton_warp`'s. A kernel takes its form as a
parameter whose default is the switch, so one test binary holds both forms.

`WARP_ON_METAL` is for the tests: it opens the one-warp route on an Apple GPU,
whose simdgroups have the warp's 32 lanes and its shuffles, so that the wiring
can be checked on a laptop (`tests/physics3d/test_warp_steps_integrators.mojo`).
Nothing was timed there.

A define is read when the program is BUILT (`mojo build`): `mojo run` may take
a stale one.
"""

from std.sys import get_defined_int

comptime WARP_MPACK: Bool = get_defined_int["WARP_MPACK", 0]() != 0
comptime WARP_CRBA: Bool = WARP_MPACK or get_defined_int["WARP_CRBA", 0]() != 0
comptime WARP_CHOL_BCAST: Bool = get_defined_int["WARP_CHOL_BCAST", 0]() != 0
comptime WARP_CON_ROWS: Bool = get_defined_int["WARP_CON_ROWS", 0]() != 0
comptime WARP_HESS_SCHED: Bool = get_defined_int["WARP_HESS_SCHED", 0]() != 0
comptime WARP_LS_REGS: Bool = get_defined_int["WARP_LS_REGS", 0]() != 0
comptime WARP_ON_METAL: Bool = get_defined_int["WARP_ON_METAL", 0]() != 0
