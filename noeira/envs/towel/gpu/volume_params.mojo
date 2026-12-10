"""Per-world physical parameters of a volume flex (G6e4): each world's block
is the scene's with five of its physical values scaled, the towel's
`params.mojo` scheme on the volume.

A world carries five factors on the scene's own values (1 = the scene's):
the flex's Young's modulus, its damping, its nodes' mass, its slide
friction, and its size (every rest length, about the centre of the
block's base: the block keeps its place on the desk). The device reads
them from the towel's table of `NPW` float64 a world (`params.PW`),
derived on the host (`pack_block_params`):

| slot | value | read by |
|---|---|---|
| `PW_STIFF` (`PW_MEM`'s slot) | the stiffness factor, young x size | `vpk`, `vmk` |
| `PW_DAMP` | the damping factor | `vpk`, `vmk` |
| `PW_MASS`, `PW_IMASS` | the nodes' mass factor and its inverse | `armk`, `rowk` |
| `PW_FRIC` | the slide friction factor | `vconk` |
| `PW_SIZE` | the size factor | `vgk`, `vpk`, `vobsk` |
| `PW_CX..CZ` | the size's centre: the base's (the same in every world) | the same |

WHY FACTORS ARE EXACT. A cell's stiffness (`flexcomp.linear_stiffness_cell`)
is the integral of B'DB over the cell: linear in Young's modulus at a
fixed Poisson ratio (D is), and, at rest positions scaled by s, B scales
by 1/s and the volume by s^3, so K by s. The corotation is scale-free (the
deformation gradient divides by the cell's rest extent, which scales with
it), and K annihilates translations, so the size's centre does not enter
the force. The nodes' mass is the flexcomp's total over its nodes; a node
body's mass enters the mass matrix's diagonal, the gravity and its solver
weight (its inverse mass) and nothing else. The contacts' friction is
re-mixed per world as the towel's (`chain.conk`): at equal priority the
larger of the geom's and the flex's (scaled), else the higher priority's,
floored at mjMINMU.

A factor of exactly 1 leaves every product bit for bit the scene's.
"""

from .params import NPW, PW_MEM, PW_DAMP, PW_MASS, PW_IMASS, PW_FRIC, PW_SIZE, PW_CX, PW_CY, PW_CZ

comptime PW_STIFF = PW_MEM  # the volume's stiffness factor: young x size


@fieldwise_init
struct BlockParams(Copyable, Movable, ImplicitlyCopyable, Writable):
    """Factors on the scene's values; 1 is the scene's. All must be > 0
    except `damping` (>= 0). `size` scales every rest length about the
    centre of the block's base (the flex radius and the contacts' margins
    stay the scene's)."""

    var young: Float64
    var damping: Float64
    var mass: Float64
    var friction: Float64
    var size: Float64

    def __init__(out self):
        self.young = 1.0
        self.damping = 1.0
        self.mass = 1.0
        self.friction = 1.0
        self.size = 1.0

    def check(self) raises:
        if not (self.young > 0.0 and self.mass > 0.0 and self.friction > 0.0 and self.size > 0.0
                and self.damping >= 0.0):
            raise Error("BlockParams: young, mass, friction and size must be > 0, damping >= 0")


def pack_block_params(p: BlockParams, cx: Float64, cy: Float64, cz: Float64) -> List[Float64]:
    """World p's `NPW` slots, the size about (cx, cy, cz)."""
    var o = List[Float64](length=NPW, fill=0.0)
    o[PW_STIFF] = p.young * p.size
    o[PW_DAMP] = p.damping
    o[PW_MASS] = p.mass
    o[PW_IMASS] = 1.0 / p.mass
    o[PW_FRIC] = p.friction
    o[PW_SIZE] = p.size
    o[PW_CX] = cx
    o[PW_CY] = cy
    o[PW_CZ] = cz
    return o^
