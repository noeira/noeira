"""The switches of the one-warp kernels' newer forms, one a change.

Each changes how a world's work is laid out on its warp, not what is computed.
A build takes or leaves one with a define, for an A/B:

    mojo build -D WARP_MPACK=0 ...

| define             | default | change                                         |
|--------------------|---------|------------------------------------------------|
| `WARP_CRBA`        | on      | the mass matrix on one warp                    |
|                    |         | (`dynamics/warp_crba`)                         |
| `WARP_MPACK`       | on      | that kernel writes `M` as a packed lower       |
|                    |         | triangle, armature included, and the solves    |
|                    |         | read it so (turns `WARP_CRBA` on)              |
| `WARP_CON_ROWS`    | on      | a contact's rows with its dofs across the lanes|
| `WARP_LS_REGS`     | on      | the line search's rows in registers            |
| `WARP_SOLVE_BCAST` | on      | in the two solves outside the Newton kernel    |
|                    |         | (`chol_solve_warp`, `eulerdamp_warp`), a       |
|                    |         | Cholesky that keeps a lane's row in registers  |
|                    |         | and sends each finished column once            |
|                    |         | (`dynamics/warp_chol`; up to 35 dofs)          |
| `WARP_CHOL_BCAST`  | off     | that Cholesky in the Newton kernel too (turns  |
|                    |         | `WARP_SOLVE_BCAST` on)                         |
| `WARP_HESS_SCHED`  | off     | the Hessian's pairs of dofs, a fixed column a  |
|                    |         | lane                                           |

`WARP_CON_ROWS`, `WARP_LS_REGS` and `WARP_HESS_SCHED` are
`solver/newton_warp`'s. A kernel takes its form as a parameter whose default is
the switch, so one test binary holds both forms.

Measured on an RTX 5090 (16 Dec 2026, 4,096 worlds): those that are on take the
G1's control step from 2.83 to 2.42 ms. `WARP_CHOL_BCAST` takes the G1's Newton
kernel from 137 registers to 174, past the 168 that let 12 worlds on an SM, and
its step is 7 % longer; `WARP_HESS_SCHED` makes it 1 % longer.

`WARP_ON_METAL` is for the tests: it opens the one-warp route on an Apple GPU,
whose simdgroups have the warp's 32 lanes and its shuffles, so that the wiring
can be checked on a laptop (`tests/physics3d/test_warp_steps_integrators.mojo`).
Nothing was timed there.

A define is read when the program is BUILT (`mojo build`): `mojo run` may take
a stale one.
"""

from std.sys import get_defined_int

comptime WARP_MPACK: Bool = get_defined_int["WARP_MPACK", 1]() != 0
comptime WARP_CRBA: Bool = WARP_MPACK or get_defined_int["WARP_CRBA", 1]() != 0
comptime WARP_CHOL_BCAST: Bool = get_defined_int["WARP_CHOL_BCAST", 0]() != 0
comptime WARP_SOLVE_BCAST: Bool = (
    WARP_CHOL_BCAST or get_defined_int["WARP_SOLVE_BCAST", 1]() != 0
)
comptime WARP_CON_ROWS: Bool = get_defined_int["WARP_CON_ROWS", 1]() != 0
comptime WARP_HESS_SCHED: Bool = get_defined_int["WARP_HESS_SCHED", 0]() != 0
comptime WARP_LS_REGS: Bool = get_defined_int["WARP_LS_REGS", 1]() != 0
comptime WARP_ON_METAL: Bool = get_defined_int["WARP_ON_METAL", 0]() != 0
