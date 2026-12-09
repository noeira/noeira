"""Per-world physical parameters (G6b): each world's towel is the scene's
with six of its physical values scaled.

A world carries six factors on the scene's own values (1 = the scene's):
the shell's Young's modulus and thickness, its damping, the vertices'
mass, the shell's slide friction, and its size (every rest length, about
the towel's centre). The device reads them from a table of `NPW` float64 a
world (`PW`), derived on the host (`pack_params`):

| slot | value | read by |
|---|---|---|
| `PW_MEM` | membrane stiffness factor, young x thickness / size^2 | `g2k` |
| `PW_BEND`, `PW_BEND16` | bending factors, young x thickness^3 / size^2 (entries 0-15), / size^3 (entry 16) | `g2k` |
| `PW_DAMP` | the damping factor | `g2k`, `mtk` |
| `PW_MASS`, `PW_IMASS` | the vertices' mass factor and its inverse | `armk`, `rowk` |
| `PW_FRIC` | the slide friction factor | `conk` |
| `PW_SIZE` | the size factor | `g2k`, `g4k`, `obsk` |
| `PW_CX..CZ` | the first shell's centre (the task's; the same in every world) | `obsk` |

SEVERAL SHELLS OF SEVERAL MATERIALS. The scene's per-shell values are a
static table of `NSHM` float64 a shell (`SHM`, built by `tables`): its
damping, its slide friction, its radius and its centre. A world's damping
is a shell's times `PW_DAMP`, its friction a shell's times `PW_FRIC`, and
its rest positions are scaled about their own shell's centre, so the
factors act on every shell alike. Each product is the one the single
shell's table held before (the scene's value times the factor, in
float64), so one shell steps bit for bit as it did.

WHY FACTORS ARE EXACT. The shell's stiffness tables are linear in its
elastic moduli: the membrane's (`flexcomp_shell._membrane`) in
`young * thickness` (mu and lambda both carry `young`, the measure carries
`thickness`; Poisson's ratio stays the scene's), the bending's
(`_bending`) in its rigidity `young * thickness^3 / (12 (1 - nu^2))`. Both
are homogeneous in the rest geometry: scaling every rest position by s
scales the membrane table by s^-2 (its basis is s^2 / area^2, its measure
an area), the bending table's 16 stencil entries by s^-2 (cotangents over
an area) and its 17th by s^-3, and the rest lengths by s. A vertex body is
three slides on the world: its mass enters the mass matrix's diagonal, the
gravity and its solver weight (`body_invweight0`, its inverse mass) and
nothing else. So each table times its factor is the table of the scene
built with the scaled values, up to roundoff. The contacts' friction is
re-mixed per world (`FMX`, MuJoCo's rule: `mix_contact_params`): at equal
priority the larger of the geom's and the shell's (of two shells' at a
contact between them, each scaled), else the higher priority's, then
floored at `mjMINMU`. The other contact parameters (spin
and roll friction, solref, solimp, the flex radius) stay the scene's: a
condim-3 contact reads no friction but the slide's.

A world's rest positions are `rest_pos`: the scene's, or at a size other
than 1 the scene's scaled about its shell's centre; its observed
keypoints, its reward's rest positions and the task's parameters (the
fold's line: the mid-point of its two x-extreme corners, as the CPU env
takes it) follow.

A factor of exactly 1 leaves every product bit for bit the scene's, so a
world at `TowelParams()` steps as G6a's chain did.

THE SETTER (`So101TowelBatchedGpuEnv.set_params`) writes the pending table
(`PWN`); a world takes its pending parameters when it is reset
(`env_kernels.resetk`), so an episode keeps its own.
"""

comptime NPW = 12  # float64 a world
comptime PW_MEM = 0
comptime PW_BEND = 1
comptime PW_DAMP = 2
comptime PW_MASS = 3
comptime PW_IMASS = 4
comptime PW_FRIC = 5
comptime PW_SIZE = 6
comptime PW_BEND16 = 7
comptime PW_CX = 8  # the first shell's centre (the scene's, the same in every world)
comptime PW_CY = 9
comptime PW_CZ = 10

# the shells' table (`SHM`), `NSHM` float64 a shell
comptime NSHM = 6
comptime SH_DAMP = 0  # the shell's damping
comptime SH_FRIC = 1  # its slide friction
comptime SH_RAD = 2  # its radius
comptime SH_CX = 3  # its centre (x, y, z): its rest positions scale about it

# `FMX`'s modes, `NFMX` float64 an entry: one entry a (walk geom, shell),
# then one a (shell, shell) for the shells' own contacts:
# [mode, the geom's slide friction, the shell's (or the two shells' mix)]
comptime NFMX = 3
comptime FM_MAX = 0  # equal priorities: the larger of the geom's and the shell's, scaled
comptime FM_GEOM = 1  # the geom's priority is higher: the scene's mix
comptime FM_SHELL = 2  # the shell's priority is higher (or a self contact): the shell's, scaled
comptime FM_PAIR = 3  # two shells at equal priorities: the larger of the two, each scaled


@always_inline
def rest_pos(x0: Float64, c: Float64, s: Float64) -> Float64:
    """A rest coordinate of a world of size factor s: the scene's `x0`, or
    `x0` scaled by s about the centre's coordinate c. Every kernel that
    reads a rest position goes through here, so they agree to the bit."""
    if s == 1.0:
        return x0
    return c + s * (x0 - c)


@fieldwise_init
struct TowelParams(Copyable, Movable, ImplicitlyCopyable, Writable):
    """Factors on the scene's values; 1 is the scene's. All must be > 0
    except `damping` (>= 0). `size` scales every rest length about the
    towel's centre (the flex radius stays the scene's)."""

    var young: Float64
    var thickness: Float64
    var damping: Float64
    var mass: Float64
    var friction: Float64
    var size: Float64

    def __init__(out self):
        self.young = 1.0
        self.thickness = 1.0
        self.damping = 1.0
        self.mass = 1.0
        self.friction = 1.0
        self.size = 1.0

    def check(self) raises:
        if not (self.young > 0.0 and self.thickness > 0.0 and self.mass > 0.0 and self.friction > 0.0
                and self.size > 0.0 and self.damping >= 0.0):
            raise Error("TowelParams: young, thickness, mass, friction and size must be > 0, damping >= 0")


def pack_params(p: TowelParams, cx: Float64, cy: Float64, cz: Float64) -> List[Float64]:
    """World p's `NPW` slots, from the first shell's centre."""
    var o = List[Float64](length=NPW, fill=0.0)
    var t = p.thickness
    var s = p.size
    var t3 = p.young * (t * t * t)
    o[PW_MEM] = p.young * t / (s * s)
    o[PW_BEND] = t3 / (s * s)
    o[PW_BEND16] = t3 / (s * s * s)
    o[PW_DAMP] = p.damping
    o[PW_MASS] = p.mass
    o[PW_IMASS] = 1.0 / p.mass
    o[PW_FRIC] = p.friction
    o[PW_SIZE] = s
    o[PW_CX] = cx
    o[PW_CY] = cy
    o[PW_CZ] = cz
    return o^
