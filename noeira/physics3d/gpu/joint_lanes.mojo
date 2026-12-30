"""How a kernel that walks one world's joints is spread over the device.

The integrators' small stages (armature, net force, writeback, integration,
warm start) and a few others do a handful of operations a joint, and no joint
reads what another writes. They used to run on ONE THREAD A WORLD: 4,096
worlds are 4,096 threads in 64 blocks, on a card with 170 multiprocessors,
each thread walking its world's joints in turn while the 32 threads of its
warp read words one world apart. On the G1 at 4,096 worlds (RTX 5090) such a
launch takes 5 to 29 us, when the whole bias-force kernel, one warp a world,
takes 17.

With `LANES = JOINT_LANES` a world is one block of 32 threads and lane `l`
takes joints `l`, `l + 32`, ... The formulas are the same functions: they take
`lane` and `lanes` and step through the joints with them, `(0, 1)` being the
whole world on one thread, as the CPU calls them. So the two forms give the
same bits.

THE RULE FOR A STAGE TO TAKE LANES: everything it writes belongs to one joint
(or one contact, one actuator), and it reads nothing another joint's turn
writes. A joint owns its dofs and its coordinates. There is no barrier.
"""

from std.sys import get_defined_int
from max.gpu import thread_idx, block_idx, block_dim
from max.gpu.host import DeviceContext
from .warp_steps import WARP_ON_METAL

# One warp. `-D JOINT_LANES=0` builds the one-thread form, for an A/B.
comptime JOINT_LANES: Int = 32
comptime _LANES_ON: Bool = get_defined_int["JOINT_LANES", 1]() != 0

# Below this many dofs a world is a few operations, and one thread has them.
comptime JOINT_LANES_MIN_NV: Int = 6

# Threads a block of the one-thread form.
comptime _ONE_THREAD_TPB: Int = 64


def joint_lanes_route[NV: Int]() -> Bool:
    """The compile-time half of the rule: is this world worth a warp?"""
    return _LANES_ON and NV >= JOINT_LANES_MIN_NV


def joint_lanes_live(ctx: DeviceContext[]) -> Bool:
    """The run-time half. NVIDIA only: the other devices were not timed
    (`warp_steps.WARP_ON_METAL`, for the tests)."""
    return ctx.api() == "cuda" or WARP_ON_METAL


def lanes_grid[LANES: Int, BATCH: Int]() -> Int:
    """Blocks of a launch of `LANES` threads a world."""
    comptime if LANES == 1:
        return (BATCH + _ONE_THREAD_TPB - 1) // _ONE_THREAD_TPB
    return BATCH


def lanes_block[LANES: Int]() -> Int:
    """Threads a block of a launch of `LANES` threads a world."""
    comptime if LANES == 1:
        return _ONE_THREAD_TPB
    return LANES


@always_inline
def lanes_world[LANES: Int]() -> Int:
    """This thread's world (past the batch on the last block's tail)."""
    comptime if LANES == 1:
        return Int(block_dim.x * block_idx.x + thread_idx.x)
    return Int(block_idx.x)


@always_inline
def lanes_lane[LANES: Int]() -> Int:
    """This thread's lane in its world."""
    comptime if LANES == 1:
        return 0
    return Int(thread_idx.x)
