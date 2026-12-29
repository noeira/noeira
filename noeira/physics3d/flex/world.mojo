"""The flexes of a scene, as the integrator sees them: their contacts.

`FlexWorld` is the provider `EulerIntegrator[..., FLEX=FlexWorld[DTYPE]]` owns
(`constraints/contact_sides.mojo`). After ordinary contact detection, on the
host, `after_detection` adds the flexes' own contacts to the step's contact
records, and for each of them the set of node bodies and weights its flex
side stands for; the Newton solve then builds that contact's rows and prices
it from the set, and everything after the rows (impedance, pyramid or
elliptic cone, the force written back in the record) is the code every
contact goes through.

WHAT IS DETECTED TODAY, for geoms of the world body: a PLANE against the
VERTICES of an interpolated flex (`flex/collide.mojo`); a SPHERE or a CAPSULE
against its active TETRAHEDRA (`flex/elem.mojo`, and the convex routine for
a flat tetrahedron, as MuJoCo falls back); a BOX, a CYLINDER or an ELLIPSOID
against the same tetrahedra by the convex routine (`flex/convex.mojo`); each
reduced to 50 contacts per geom as MuJoCo does. A mesh or a height field
that may collide with a flex raises. The contact's parameters are mixed from the geom's and
the flex's by the rule of two geoms (`mj_contactParam`), its margin and gap
are the SUMS of the two; it is detected within margin + gap and acts from
the margin.

A flex contact's record has `CONTACT_IDX_BODY_A` = a side code (at or below
-2) and `BODY_B` = -1 or the geom's body. The flex contacts are detected after
the ones ordinary detection found, per geom in vertex or element order, and
the whole list is then put in MuJoCo's order (`_mujoco_order`): by the
signature of the bodyflex pair, a flex being the bodyflex `nbody + f`, so a
flex's contacts are INTERLEAVED with the rigid ones. A SHELL's contacts with the
world's geoms follow MuJoCo's midphase (`mj_collideTree`: its leaf tests,
the planes first; `flex/selfcollide.geom_elem_leaf`). Two SHELLS whose
bitmasks meet (`canCollide2`) touch through their triangles
(`_shell_pair_contacts`, MuJoCo's `mjc_ElemElem`: every pair of elements
whose boxes are within the margins' and gaps' sum and that share no body,
the margins and gaps summed, the parameters mixed as two geoms'), then
each shell's SELF-CONTACTS come last (`_shell_self_contacts`,
`flex/selfcollide.mojo`). A contact between two triangles has `BODY_A`
and `BODY_B` both side codes. Whatever reads `BODY_A` as a body id has to
know: the solve does; `rne_post` (cfrc_ext), the touch sensors, `lane_dr` and
`discrete` do not, and none of them is wired with `FLEX`.

UNDER `discrete` (`EulerIntegrator[..., DISCRETE=True, FLEX=...]`) the
flexes' stiffness is part of the metric: `build_metric` leaves it as rows
for the solve (`flex/metric.mojo`).

LIMITS: the host, one environment (`BATCH` 1), the Newton solver, the Euler
step; geoms of the world body; `condim` at most 3 (a vertex has no
rotation); default `solmix` on both sides; a centred flex whose nodes sit at
their rest positions on three world-axis slides (see `passive.mojo`).

The passive force is fed by `apply_passive`, before the step, as
`apply_flex_passive` does (the same routine).

Gates: `tests/physics3d/test_flex_contact_step_vs_mujoco.mojo`; two shells,
`tests/physics3d/test_flex_shell_pair_vs_mujoco.mojo`.
"""

from ..fields import Model, Data, DimsLike
from ..constants import GEOM_PLANE, GEOM_SPHERE, GEOM_CAPSULE, GEOM_BOX, GEOM_MESH
from ..constraints.contact_sides import ContactSides, side_code
from ..kinematics.quat_math import quat_rotate, gpu_quat_rotate, gpu_quat_mul
from ..collision.contact_detection import mix_contact_params
from ..gpu.constants import (
    CONTACT_SIZE,
    CONTACT_IDX_BODY_A,
    CONTACT_IDX_BODY_B,
    CONTACT_IDX_POS_X,
    CONTACT_IDX_POS_Y,
    CONTACT_IDX_POS_Z,
    CONTACT_IDX_NX,
    CONTACT_IDX_NY,
    CONTACT_IDX_NZ,
    CONTACT_IDX_DIST,
    CONTACT_IDX_INCLUDEMARGIN,
    CONTACT_IDX_FRICTION,
    CONTACT_IDX_FRICTION_SPIN,
    CONTACT_IDX_FRICTION_ROLL,
    CONTACT_IDX_CONDIM,
    CONTACT_IDX_SOLREF_0,
    CONTACT_IDX_SOLREF_1,
    CONTACT_IDX_SOLIMP_0,
    META_IDX_NUM_CONTACTS,
    MODEL_GEOM_SIZE,
    GEOM_IDX_TYPE,
    GEOM_IDX_BODY,
    GEOM_IDX_POS_X,
    GEOM_IDX_POS_Y,
    GEOM_IDX_POS_Z,
    GEOM_IDX_QUAT_X,
    GEOM_IDX_QUAT_Y,
    GEOM_IDX_QUAT_Z,
    GEOM_IDX_QUAT_W,
    GEOM_IDX_RADIUS,
    GEOM_IDX_HALF_LENGTH,
    GEOM_IDX_HALF_X,
    GEOM_IDX_HALF_Y,
    GEOM_IDX_HALF_Z,
    GEOM_IDX_RBOUND,
    GEOM_IDX_MESH_ID,
    MODEL_MESH_META_SIZE,
    MESH_META_IDX_VERTADR,
    MESH_META_IDX_VERTNUM,
    MODEL_META_IDX_TIMESTEP,
    MODEL_META_IDX_CCD_TOLERANCE,
    MODEL_META_IDX_CCD_ITERATIONS,
    MJ_CCD_TOLERANCE,
    MJ_CCD_ITERATIONS,
    GEOM_IDX_FRICTION,
    GEOM_IDX_FRICTION_SPIN,
    GEOM_IDX_FRICTION_ROLL,
    GEOM_IDX_CONTYPE,
    GEOM_IDX_CONAFFINITY,
    GEOM_IDX_CONDIM,
    GEOM_IDX_SOLREF_0,
    GEOM_IDX_SOLIMP_0,
    GEOM_IDX_MARGIN,
    GEOM_IDX_GAP,
    GEOM_IDX_PRIORITY,
    MODEL_JOINT_SIZE,
    JOINT_IDX_TYPE,
    JOINT_IDX_BODY_ID,
    JOINT_IDX_DOF_ADR,
    MODEL_BODY_SIZE,
    BODY_IDX_MASS,
)
from ..joint_types import JNT_SLIDE
from .bend import SHELL_BEND_SIZE
from .interp import flex_interp_vertices
from .passive import FlexNodes, apply_flex_passive
from .collide import (
    FlexContact,
    plane_flex_contacts,
    reduce_flex_contacts,
    flex_vertex_weights,
)
from .elem import capsule_tetrahedron, flex_elem_weights, tri_weights
from .tri import sphere_triangle, box_triangle, capsule_triangle, CONTACT_REC
from .tritri import triangle_triangle_contact
from .boxtet import box_tetrahedron
from .dedup import dedup_flex_contacts, keep_flex_contacts
from .convex import (
    ConvexScratch, convex_tetrahedron, convex_tetrahedron_mesh, convex_elem_supported, convex_elem_elem,
)
from noeira.core.tiles import DYN1, DYN2, rl1, rl2
from layout import TileTensor
from .selfcollide import (
    geom_elem_leaf,
    SELF_NONE,
    SELF_NARROW,
    elem_aabbs,
    sap_axis,
    sap_pairs,
    elem_bodies,
    direct_pairs,
    elem_pair_kept,
)
from .metric import flex_stiffness_modes, flex_metric_rows_sparse
from .shell import FlexShell, shell_edges, shell_passive, shell_stiffness
from std.memory import ArcPointer
from ..solver.sparse_metric import SparseMetric


struct ShellBody[DTYPE: DType](Copyable, Movable):
    """A 2D flex (`flex/shell.mojo`) and where its vertices are: vertex `i`
    is a body on three world slides, at `vert0[3 i : 3 i + 3]` when its
    `qpos` is 0, its x slide at `qadr[i]` in `qpos` and `dofadr[i]` in
    `qvel`. The dofs must be in vertex order (the stiffness's lower
    triangle is taken by vertex index). A PINNED vertex has `qadr` and
    `dofadr` -1: it stays at `vert0` (MuJoCo's `flex_vert` on the world),
    its forces and stiffness rows go nowhere."""

    var shell: FlexShell[Self.DTYPE]
    var vert0: List[Scalar[Self.DTYPE]]
    var qadr: List[Int]
    var dofadr: List[Int]
    # the model's timestep (the membrane's damping is per step)
    var timestep: Scalar[Self.DTYPE]
    # contacts (`set_contact`; none until it is called): each vertex's body,
    # and the flex's contact parameters as MuJoCo compiles them
    var vert_body: List[Int]
    var radius: Scalar[Self.DTYPE]
    var margin: Scalar[Self.DTYPE]
    var gap: Scalar[Self.DTYPE]
    var condim: Int
    var priority: Int
    var contype: Int
    var conaffinity: Int
    var friction: List[Scalar[Self.DTYPE]]
    var solref: List[Scalar[Self.DTYPE]]
    var solimp: List[Scalar[Self.DTYPE]]
    # its self-collision, `flex/selfcollide.mojo`'s `SELF_*` (MuJoCo's
    # `flex_selfcollide`); none until set
    var selfcollide: Int
    # False under `<flag midphase="disable">` (see `_shell_contacts`)
    var midphase: Bool

    def __init__(
        out self,
        var shell: FlexShell[Self.DTYPE],
        var vert0: List[Scalar[Self.DTYPE]],
        var qadr: List[Int],
        var dofadr: List[Int],
        timestep: Scalar[Self.DTYPE],
    ) raises:
        if len(vert0) != 3 * shell.nvert or len(qadr) != shell.nvert or len(dofadr) != shell.nvert:
            raise Error("ShellBody: vert0, qadr and dofadr do not match the shell's vertices")
        var last = -1
        var free = 0
        for i in range(shell.nvert):
            if (qadr[i] < 0) != (dofadr[i] < 0):
                raise Error("ShellBody: a vertex is pinned in qpos and not in qvel")
            if dofadr[i] < 0:
                continue
            free += 1
            if dofadr[i] <= last:
                raise Error("ShellBody: the vertices' dofs are not in vertex order")
            last = dofadr[i]
        if free == 0:
            raise Error("ShellBody: every vertex is pinned")
        self.shell = shell^
        self.vert0 = vert0^
        self.qadr = qadr^
        self.dofadr = dofadr^
        self.timestep = timestep
        self.vert_body = List[Int]()
        self.radius = Scalar[Self.DTYPE](0)
        self.margin = Scalar[Self.DTYPE](0)
        self.gap = Scalar[Self.DTYPE](0)
        self.condim = 3
        self.priority = 0
        self.contype = 0
        self.conaffinity = 0
        self.friction = List[Scalar[Self.DTYPE]]()
        self.solref = List[Scalar[Self.DTYPE]]()
        self.solimp = List[Scalar[Self.DTYPE]]()
        self.selfcollide = SELF_NONE
        self.midphase = True

    def set_contact(
        mut self,
        var vert_body: List[Int],
        radius: Scalar[Self.DTYPE],
        margin: Scalar[Self.DTYPE],
        gap: Scalar[Self.DTYPE],
        condim: Int,
        priority: Int,
        contype: Int,
        conaffinity: Int,
        var friction: List[Scalar[Self.DTYPE]],
        var solref: List[Scalar[Self.DTYPE]],
        var solimp: List[Scalar[Self.DTYPE]],
    ) raises:
        """The shell's contacts with the world's geoms: `vert_body[i]` is
        vertex i's body; the rest as MuJoCo's `flex_*` contact fields
        (friction 3, solref 2, solimp 5)."""
        if len(vert_body) != self.shell.nvert:
            raise Error("ShellBody.set_contact: one body per vertex")
        if len(friction) != 3 or len(solref) != 2 or len(solimp) != 5:
            raise Error("ShellBody.set_contact: friction 3, solref 2, solimp 5")
        self.vert_body = vert_body^
        self.radius = radius
        self.margin = margin
        self.gap = gap
        self.condim = condim
        self.priority = priority
        self.contype = contype
        self.conaffinity = conaffinity
        self.friction = friction^
        self.solref = solref^
        self.solimp = solimp^

    def add_passive[
        D: DimsLike, BATCH: Int
    ](self, mut d: Data[Self.DTYPE, D, BATCH]):
        """ADD the shell's elastic and damping force to `d.qfrc`, env 0."""
        var xpos = List[Scalar[Self.DTYPE]]()
        var vel = List[Scalar[Self.DTYPE]]()
        var length = List[Scalar[Self.DTYPE]]()
        var rate = List[Scalar[Self.DTYPE]]()
        var spring = List[Scalar[Self.DTYPE]]()
        var damper = List[Scalar[Self.DTYPE]]()
        self.state[Self.DTYPE, D, BATCH](d, xpos, vel)
        shell_edges[Self.DTYPE](self.shell, xpos, vel, length, rate)
        shell_passive[Self.DTYPE](self.shell, self.timestep, xpos, vel, length, rate, spring, damper)
        for i in range(self.shell.nvert):
            var da = self.dofadr[i]
            if da < 0:
                continue
            for r in range(3):
                d.qfrc.data[da + r] += spring[3 * i + r] + damper[3 * i + r]

    def add_metric[
        DT: DType, D: DimsLike, BATCH: Int
    ](
        self, d: Data[DT, D, BATCH], h: Float64,
        mut ei: List[Int], mut ej: List[Int], mut ev: List[Float64],
        mut shift: List[Float64],
    ) raises:
        """Append `(h^2 + h damping) K` as lower entries (dof indices) and
        add `-h K qvel` to `shift`, K at the current state, env 0."""
        comptime S = Scalar[Self.DTYPE]
        var xpos = List[S]()
        var vel = List[S]()
        var length = List[S]()
        var rate = List[S]()
        var diag = List[S]()
        var offd = List[S]()
        self.state[DT, D, BATCH](d, xpos, vel)
        shell_edges[Self.DTYPE](self.shell, xpos, vel, length, rate)
        shell_stiffness[Self.DTYPE](self.shell, S(1), xpos, length, diag, offd)
        # `mj_effFlexDamping`: a negative damping is left to the force
        var dw = h * h + h * max(Float64(self.shell.damping), 0.0)
        if dw <= 0.0:
            raise Error("ShellBody: the metric needs a positive timestep")
        # ⚠ Raw pointers into lists sized once: the same entries and the
        # same shift sums in the same order as `append` and `shift[k] -=`
        # on the `List`s, which cost 72 us a call on D0's towel (each `-=`
        # a load and a store the compiler could not keep apart); now 37.
        var dap = self.dofadr.unsafe_ptr()
        var pa = self.shell.pair_a.unsafe_ptr()
        var pb = self.shell.pair_b.unsafe_ptr()
        var n = 0
        for i in range(self.shell.nvert):
            if dap[unsafe_offset=i] >= 0:
                n += 6
        for p in range(self.shell.pair_count()):
            if dap[unsafe_offset=pa[unsafe_offset=p]] >= 0 and dap[unsafe_offset=pb[unsafe_offset=p]] >= 0:
                n += 9
        var w = len(ev)
        ei.resize(w + n, 0)
        ej.resize(w + n, 0)
        ev.resize(w + n, 0.0)
        var eip = ei.unsafe_ptr()
        var ejp = ej.unsafe_ptr()
        var evp = ev.unsafe_ptr()
        var shp = shift.unsafe_ptr()
        var dgp = diag.unsafe_ptr()
        var odp = offd.unsafe_ptr()
        var qv = d.qvel.data.unsafe_ptr()
        for i in range(self.shell.nvert):
            var da = dap[unsafe_offset=i]
            if da < 0:
                continue
            for r in range(3):
                for c in range(3):
                    var k = Float64(dgp[unsafe_offset=9 * i + 3 * r + c])
                    shp[unsafe_offset=da + r] -= h * k * Float64(qv[unsafe_offset=da + c])
                    if c <= r:
                        eip[unsafe_offset=w] = da + r
                        ejp[unsafe_offset=w] = da + c
                        evp[unsafe_offset=w] = dw * k
                        w += 1
        for p in range(self.shell.pair_count()):
            var da = dap[unsafe_offset=pa[unsafe_offset=p]]
            var db = dap[unsafe_offset=pb[unsafe_offset=p]]
            if da < 0 or db < 0:
                # a pinned vertex's block couples to no dof
                continue
            for r in range(3):
                for c in range(3):
                    var k = Float64(odp[unsafe_offset=9 * p + 3 * r + c])
                    # block (a, b): rows da.., columns db..; db > da, so its
                    # lower mirror is (db + c, da + r)
                    shp[unsafe_offset=da + r] -= h * k * Float64(qv[unsafe_offset=db + c])
                    shp[unsafe_offset=db + c] -= h * k * Float64(qv[unsafe_offset=da + r])
                    eip[unsafe_offset=w] = db + c
                    ejp[unsafe_offset=w] = da + r
                    evp[unsafe_offset=w] = dw * k
                    w += 1

    def state[
        DT: DType, D: DimsLike, BATCH: Int
    ](
        self, d: Data[DT, D, BATCH],
        mut xpos: List[Scalar[Self.DTYPE]], mut vel: List[Scalar[Self.DTYPE]],
    ):
        """The vertices' world positions and velocities, environment 0."""
        var n = self.shell.nvert
        xpos.clear()
        xpos.resize(3 * n, Scalar[Self.DTYPE](0))
        vel.clear()
        vel.resize(3 * n, Scalar[Self.DTYPE](0))
        for i in range(n):
            if self.qadr[i] < 0:
                for r in range(3):
                    xpos[3 * i + r] = self.vert0[3 * i + r]
                continue
            for r in range(3):
                xpos[3 * i + r] = self.vert0[3 * i + r] + d.qpos.data[self.qadr[i] + r].cast[Self.DTYPE]()
                vel[3 * i + r] = d.qvel.data[self.dofadr[i] + r].cast[Self.DTYPE]()


struct FlexBody[DTYPE: DType](Copyable, Movable):
    """One interpolated flex with what its contacts need: the nodes' bodies,
    the vertices' rest coordinates and cells, and MuJoCo's `flex_*` contact
    fields (`flex_radius`, `flex_margin`, `flex_gap`, `flex_condim`,
    `flex_priority`, `flex_friction`, `flex_solref`, `flex_solimp`,
    `flex_contype`, `flex_conaffinity`)."""

    var nodes: FlexNodes[Self.DTYPE]
    var node_body: List[Int]
    var vert0: List[Scalar[Self.DTYPE]]
    var vertcell: List[Int]
    # `flex_elem` (four vertices per tetrahedron), `flex_elemlayer`, and
    # `flex_activelayers`: an element collides when its layer is below it
    var elem: List[Int]
    var elemlayer: List[Int]
    var activelayers: Int
    var radius: Scalar[Self.DTYPE]
    var margin: Scalar[Self.DTYPE]
    var gap: Scalar[Self.DTYPE]
    var condim: Int
    var priority: Int
    var contype: Int
    var conaffinity: Int
    var friction: List[Scalar[Self.DTYPE]]
    var solref: List[Scalar[Self.DTYPE]]
    var solimp: List[Scalar[Self.DTYPE]]
    # the stiffness of each cell as a sum of `l l'` (`flex/metric.mojo`):
    # the vectors, the cell of each, and what they leave of the matrices
    var modes: List[Scalar[Self.DTYPE]]
    var mode_cell: List[Int]
    var mode_residual: Scalar[Self.DTYPE]

    def __init__(
        out self,
        var nodes: FlexNodes[Self.DTYPE],
        var node_body: List[Int],
        var vert0: List[Scalar[Self.DTYPE]],
        var vertcell: List[Int],
        var elem: List[Int],
        var elemlayer: List[Int],
        activelayers: Int,
        radius: Scalar[Self.DTYPE],
        margin: Scalar[Self.DTYPE],
        gap: Scalar[Self.DTYPE],
        condim: Int,
        priority: Int,
        contype: Int,
        conaffinity: Int,
        var friction: List[Scalar[Self.DTYPE]],
        var solref: List[Scalar[Self.DTYPE]],
        var solimp: List[Scalar[Self.DTYPE]],
    ):
        var modes = List[Scalar[Self.DTYPE]]()
        var mode_cell = List[Int]()
        self.mode_residual = flex_stiffness_modes[Self.DTYPE](
            nodes.flex, modes, mode_cell
        )
        self.modes = modes^
        self.mode_cell = mode_cell^
        self.nodes = nodes^
        self.node_body = node_body^
        self.vert0 = vert0^
        self.vertcell = vertcell^
        self.elem = elem^
        self.elemlayer = elemlayer^
        self.activelayers = activelayers
        self.radius = radius
        self.margin = margin
        self.gap = gap
        self.condim = condim
        self.priority = priority
        self.contype = contype
        self.conaffinity = conaffinity
        self.friction = friction^
        self.solref = solref^
        self.solimp = solimp^


comptime _SELF_CONTACT_KEY: Int = 1 << 62
"""The sort key of a flex self-contact: after every bodyflex pair, as
`mj_collision` runs the self-collisions after the broadphase's pairs."""


@always_inline
def bodyflex_signature(a: Int, b: Int) -> Int:
    """MuJoCo's signature of a bodyflex pair, `(min << 16) + max`
    (`mj_broadphase`, `mj_collision`); the world is 0."""
    var lo = a if a < b else b
    var hi = b if a < b else a
    return (lo << 16) + hi


def _elem_elem[
    DTYPE: DType
](
    el1: List[Int], e1: Int, x1: List[Scalar[DTYPE]], r1: Scalar[DTYPE],
    el2: List[Int], e2: Int, x2: List[Scalar[DTYPE]], r2: Scalar[DTYPE],
    margin: Scalar[DTYPE],
    ccd_tol: Scalar[DTYPE],
    ccd_iter: Int,
    mut scratch: ConvexScratch[DTYPE],
    mut con: FlexContact[DTYPE],
) -> Int:
    """`mjc_ElemElem` for two triangles past its filters: the closed form
    (`flex/tritri.mojo`), and the convex routine for one without an area. The
    normal points from the first to the second."""
    comptime S = Scalar[DTYPE]
    var a = Array[Array[S, 3], 3](fill=Array[S, 3](fill=S(0)))
    var b = Array[Array[S, 3], 3](fill=Array[S, 3](fill=S(0)))
    for i in range(3):
        for k in range(3):
            a[i][k] = x1[3 * el1[3 * e1 + i] + k]
            b[i][k] = x2[3 * el2[3 * e2 + i] + k]
    var rec = Array[S, CONTACT_REC](fill=S(0))
    var n = triangle_triangle_contact[DTYPE](margin, a, r1, b, r2, rec)
    if n < 0:
        var v1 = Array[S, 12](fill=S(0))
        var v2 = Array[S, 12](fill=S(0))
        for i in range(4):
            for k in range(3):
                v1[3 * i + k] = a[i % 3][k]
                v2[3 * i + k] = b[i % 3][k]
        return convex_elem_elem[DTYPE](v1, v2, r1, r2, margin, ccd_tol, ccd_iter, scratch, con)
    if n == 1:
        con.dist = rec[0]
        con.px = rec[1]
        con.py = rec[2]
        con.pz = rec[3]
        con.nx = rec[4]
        con.ny = rec[5]
        con.nz = rec[6]
    return n


struct FlexWorld[DTYPE: DType](ContactSides, Movable):
    """The flexes of one scene and, for the current step, what each flex
    contact's side code stands for."""

    comptime ACTIVE: Bool = True

    var flexes: List[FlexBody[Self.DTYPE]]
    # the 2D flexes (shells); no contacts yet
    var shells: List[ShellBody[Self.DTYPE]]
    # `discrete`: the shells' stiffness as lower entries of the metric
    # (`(h^2 + h damping) K`, dof indices, `ment_i >= ment_j`), and the
    # step's shift `-h K qvel` (MuJoCo's `efm_c`), per dof
    var ment_i: List[Int]
    var ment_j: List[Int]
    var ment_v: List[Float64]
    var mshift: List[Float64]
    # side `k` is bodies/weights `side_start[k] .. side_start[k + 1]`
    var side_start: List[Int]
    var side_bodies: List[Int]
    var side_weights: List[Float64]
    # can the side's weights be negative (a flex of order 2)?
    var side_signs: List[Bool]
    # how many flex contacts the last step added, and the most candidates a
    # plane had before the reduction
    var ncon: Int
    var ncand: Int
    # the shells' self-contacts the last step added, as (e1, e2) per
    # contact (MuJoCo's `elem[0]`, `elem[1]`), and their count
    var self_pairs: List[Int]
    var nself: Int
    # the contacts between two shells the last step added (G6e3)
    var npair_contacts: Int
    # how many tetrahedra the last step sent to the convex routine because
    # the closed form of a sphere or a capsule gave up on them (flat ones)
    var nflat: Int
    # the convex routine's workspace
    var scratch: ConvexScratch[Self.DTYPE]
    # `discrete`: the flexes' stiffness rows of this step (`build_metric`),
    # `mrow_n` rows, row r at `mrow_idx/val[mrow_ptr[r] : mrow_ptr[r+1]]`
    # (dofs ascending), their weights and biases
    var mrow_ptr: List[Int]
    var mrow_idx: List[Int]
    var mrow_val: List[Float64]
    var mrow_D: List[Float64]
    var mrow_bias: List[Float64]
    var mrow_n: Int
    var mrow_nv: Int
    # the sparse metric of the solve (`metric_prepare` and the rest)
    var spm: ArcPointer[SparseMetric]
    # the smooth solve's cover (`_build_cover`, built once): each covered
    # vertex's first dof (ascending), the stiffness pairs and the edges as
    # vertex indices into it; empty when MuJoCo has no per-step factor
    var cover_dof0: List[Int]
    var cover_ka: List[Int]
    var cover_kb: List[Int]
    var cover_ea: List[Int]
    var cover_eb: List[Int]
    var cover_version: Int
    # MuJoCo's constraint islands for the solve (`islands`): on unless the
    # model says `<flag island="disable">` (the loader sets it)
    var island_solve: Bool
    # MuJoCo's flex id of each volume flex and each shell: the order they
    # were added in (`add_flexes` adds them in the MJCF's order); and the
    # bodyflex signature of each flex contact the last step added
    var flex_mjid: List[Int]
    var shell_mjid: List[Int]
    var con_key: List[Int]
    # Model constants `_shell_contacts` used to recompute on every step,
    # built on its first call (`geom_cache_ready`): each shell's geoms in
    # the order it walks them, and each mesh geom's hull box (centre, then
    # half sizes, from its vertices; `mesh_box_ok` false for a mesh geom
    # without a hull)
    var geom_cache_ready: Bool
    # each shell's self-collision SAP order of the last step on each axis
    # (`sap_pairs`), three per shell: entry `3 f + axis`
    var shell_sap_order: List[List[Int]]
    var shell_geom_order: List[List[Int]]
    var mesh_box: List[Scalar[Self.DTYPE]]
    var mesh_box_ok: List[Bool]
    # the model's mesh hull tables in this world's float type, for a mesh
    # against a volume's tetrahedra (`convex_tetrahedron_mesh`): vertices,
    # each vertex's first edge slot, the edge slots; built on first use
    var mesh_tables_ready: Bool
    var mesh_v: List[Scalar[Self.DTYPE]]
    var mesh_ea: List[Scalar[Self.DTYPE]]
    var mesh_e: List[Scalar[Self.DTYPE]]

    def __init__(out self):
        self.flexes = List[FlexBody[Self.DTYPE]]()
        self.shells = List[ShellBody[Self.DTYPE]]()
        self.ment_i = List[Int]()
        self.ment_j = List[Int]()
        self.ment_v = List[Float64]()
        self.mshift = List[Float64]()
        self.side_start = List[Int]()
        self.side_start.append(0)
        self.side_bodies = List[Int]()
        self.side_weights = List[Float64]()
        self.side_signs = List[Bool]()
        self.ncon = 0
        self.ncand = 0
        self.self_pairs = List[Int]()
        self.nself = 0
        self.npair_contacts = 0
        self.nflat = 0
        self.scratch = ConvexScratch[Self.DTYPE]()
        self.mrow_ptr = [0]
        self.mrow_idx = List[Int]()
        self.mrow_val = List[Float64]()
        self.spm = ArcPointer(SparseMetric())
        self.cover_dof0 = List[Int]()
        self.cover_ka = List[Int]()
        self.cover_kb = List[Int]()
        self.cover_ea = List[Int]()
        self.cover_eb = List[Int]()
        self.cover_version = 0
        self.island_solve = True
        self.mrow_D = List[Float64]()
        self.mrow_bias = List[Float64]()
        self.mrow_n = 0
        self.mrow_nv = 0
        self.flex_mjid = List[Int]()
        self.shell_mjid = List[Int]()
        self.con_key = List[Int]()
        self.geom_cache_ready = False
        self.shell_sap_order = List[List[Int]]()
        self.shell_geom_order = List[List[Int]]()
        self.mesh_box = List[Scalar[Self.DTYPE]]()
        self.mesh_box_ok = List[Bool]()
        self.mesh_tables_ready = False
        self.mesh_v = List[Scalar[Self.DTYPE]]()
        self.mesh_ea = List[Scalar[Self.DTYPE]]()
        self.mesh_e = List[Scalar[Self.DTYPE]]()

    def add(mut self, var flex: FlexBody[Self.DTYPE]):
        self.flex_mjid.append(len(self.flexes) + len(self.shells))
        self.flexes.append(flex^)

    def add_shell(mut self, var shell: ShellBody[Self.DTYPE]):
        self.shell_mjid.append(len(self.flexes) + len(self.shells))
        self.shells.append(shell^)

    def metric_shift(self, i: Int) -> Float64:
        return self.mshift[i] if i < len(self.mshift) else 0.0

    def islands(self) -> Bool:
        return self.island_solve

    def metric_links(self, mut a: List[Int], mut b: List[Int]):
        """`mj_island`'s flex union: every flex with metric terms couples
        all its vertices' (a volume's nodes') trees, a star around the first
        free one; a pinned vertex has no tree."""
        a.clear()
        b.clear()
        for f in range(len(self.shells)):
            var first = -1
            for i in range(self.shells[f].shell.nvert):
                var da = self.shells[f].dofadr[i]
                if da < 0:
                    continue
                if first < 0:
                    first = da
                else:
                    a.append(first)
                    b.append(da)
        for f in range(len(self.flexes)):
            var first = -1
            for i in range(len(self.flexes[f].nodes.dofadr)):
                var da = self.flexes[f].nodes.dofadr[i]
                if da < 0:
                    continue
                if first < 0:
                    first = da
                else:
                    a.append(first)
                    b.append(da)

    def _any_stiffness(self) -> Bool:
        """`mjd_flexStiff_any`, over the shells."""
        for f in range(len(self.shells)):
            if len(self.shells[f].shell.stiffness) > 0 or len(self.shells[f].shell.bending) > 0:
                return True
        return False

    def metric_cover(self, n: Int, mut cov: List[Bool], mut kdiag: List[Float64]):
        """MuJoCo assembles the shells' stiffness as a CSR as soon as one of
        them has a membrane or a bending (`mjd_flexStiff_any`; until 4.2 a
        bending-only model kept a constant factor instead): then every shell
        vertex's three dofs are covered (`effSimpleTriple`)."""
        cov = List[Bool](length=n, fill=False)
        kdiag = List[Float64](length=n, fill=0.0)
        if not self._any_stiffness():
            return
        for f in range(len(self.shells)):
            for i in range(self.shells[f].shell.nvert):
                if self.shells[f].dofadr[i] < 0:
                    continue  # pinned: no dof (MuJoCo's `nefmdof` counts the free)
                for r in range(3):
                    cov[self.shells[f].dofadr[i] + r] = True
        for k in range(len(self.ment_i)):
            if self.ment_i[k] == self.ment_j[k]:
                kdiag[self.ment_i[k]] += self.ment_v[k]

    def side_count(self, index: Int) -> Int:
        return self.side_start[index + 1] - self.side_start[index]

    def side_body(self, index: Int, k: Int) -> Int:
        return self.side_bodies[self.side_start[index] + k]

    def side_weight(self, index: Int, k: Int) -> Float64:
        return self.side_weights[self.side_start[index] + k]

    def side_signed(self, index: Int) -> Bool:
        return self.side_signs[index]

    def metric_row_count(self) -> Int:
        return self.mrow_n

    def metric_row_J(self, row: Int, dof: Int) -> Float64:
        var lo = self.mrow_ptr[row]
        var hi = self.mrow_ptr[row + 1]
        while lo < hi:
            var mid = (lo + hi) // 2
            if self.mrow_idx[mid] < dof:
                lo = mid + 1
            else:
                hi = mid
        if lo < self.mrow_ptr[row + 1] and self.mrow_idx[lo] == dof:
            return self.mrow_val[lo]
        return 0.0

    def metric_row_nnz(self, row: Int) -> Int:
        return self.mrow_ptr[row + 1] - self.mrow_ptr[row]

    def metric_row_index(self, row: Int, k: Int) -> Int:
        return self.mrow_idx[self.mrow_ptr[row] + k]

    def metric_row_value(self, row: Int, k: Int) -> Float64:
        return self.mrow_val[self.mrow_ptr[row] + k]

    def metric_prepare(
        self, n: Int, var mi: List[Int], var mj: List[Int], var mv: List[Float64]
    ) raises:
        var rd = List[Float64](capacity=self.mrow_n)
        for r in range(self.mrow_n):
            rd.append(self.mrow_D[r])
        # the shells' stiffness is part of the metric's matrix. One copy
        # into lists sized once: three `append`s per entry cost 60 us a
        # step on D0 (11,934 entries)
        var n0 = len(mi)
        var ne = len(self.ment_i)
        mi.resize(n0 + ne, 0)
        mj.resize(n0 + ne, 0)
        mv.resize(n0 + ne, 0.0)
        var dip = mi.unsafe_ptr()
        var djp = mj.unsafe_ptr()
        var dvp = mv.unsafe_ptr()
        var sip = self.ment_i.unsafe_ptr()
        var sjp = self.ment_j.unsafe_ptr()
        var svp = self.ment_v.unsafe_ptr()
        for k in range(ne):
            dip[unsafe_offset=n0 + k] = sip[unsafe_offset=k]
            djp[unsafe_offset=n0 + k] = sjp[unsafe_offset=k]
            dvp[unsafe_offset=n0 + k] = svp[unsafe_offset=k]
        if self.spm[].cover_version != self.cover_version:
            self.spm[].set_cover(
                self.cover_version, self.cover_dof0, self.cover_ka,
                self.cover_kb, self.cover_ea, self.cover_eb,
            )
        self.spm[].prepare(
            n, mi^, mj^, mv^, self.mrow_ptr.copy(), self.mrow_idx.copy(),
            self.mrow_val.copy(), rd^,
        )

    def metric_mul(self, v: List[Float64], mut out: List[Float64]):
        self.spm[].mul(v, out)

    def metric_factor(
        self, ei: List[Int], ej: List[Int], ev: List[Float64]
    ) raises -> Bool:
        return self.spm[].factor(ei, ej, ev)

    def metric_update(
        self, idx: List[Int], val: List[Float64], plus: Bool
    ) -> Int:
        return self.spm[].update(idx, val, plus)

    def metric_update_cost(self, idx: List[Int]) -> Int:
        return self.spm[].update_cost(idx)

    def metric_lflops(self) -> Int:
        return self.spm[].lflops()

    def metric_solve(self, b: List[Float64], mut x: List[Float64]):
        self.spm[].solve(b, x)

    def metric_solve_smooth(
        self, b: List[Float64], mut x: List[Float64], tol: Float64, cap: Int
    ) raises -> Int:
        return self.spm[].solve_smooth(b, x, tol, cap)

    def _bend_in_factor(self, f: Int, h: Float64, mass: List[Float64]) -> Bool:
        """`effCholBendFlaps`: does shell f's bending couple the vertices
        across an edge strongly enough, against their mass, for the factor to
        hold those blocks? Otherwise they are lumped: a thin cloth keeps the
        fill of its edges alone. `mass`: per dof, its slide's body's."""
        ref s = self.shells[f].shell
        if len(s.bending) == 0:
            return False
        var scale = h * h + h * max(Float64(s.damping), 0.0)
        var ne = s.edge_count()
        for t in range(s.elem_count()):
            var L = Array[Float64, 3](fill=0.0)
            for k in range(3):
                L[k] = Float64(s.length0[s.elemedge[3 * t + k]])
            var area2 = (
                ((L[0] + L[1] + L[2]) / 4.0) * (-L[0] + L[1] + L[2])
                * (L[0] - L[1] + L[2]) * (L[0] + L[1] - L[2])
            )
            if area2 <= 1e-30:
                continue
            for k in range(3):
                var e = s.elemedge[3 * t + k]
                if s.flap[2 * e + 1] == -1:
                    continue
                # 00, 11, 22 of the packed matrix
                var at = ne + SHELL_BEND_SIZE * t + (0 if k == 0 else (3 if k == 1 else 5))
                var q = scale * 2.0 * abs(Float64(s.bending[at])) * (L[k] * L[k]) / area2
                var d0 = self.shells[f].dofadr[s.flap[2 * e]]
                var d1 = self.shells[f].dofadr[s.flap[2 * e + 1]]
                var m0 = mass[d0] if d0 >= 0 else 0.0
                var m1 = mass[d1] if d1 >= 0 else 0.0
                var low = min(m0, m1) if m0 > 0.0 and m1 > 0.0 else max(m0, m1)
                if low > 0.0 and q > 0.05 * low:
                    return True
        return False

    def _build_cover(mut self, nv: Int, h: Float64, mass: List[Float64]):
        """MuJoCo's per-step factor covers the vertices of the 1D and 2D
        flexes (`effCholApplies`): here the shells, as `metric_cover`
        covers them, and none when an interpolated flex is in the scene.
        Its order is a minimum degree on the stiffness graph (the edges;
        with bending, each triangle's patch too), its pattern the edges, and
        the patches where the bending is strong (`_bend_in_factor`). Pinned vertices have no dof and no pair."""
        self.cover_dof0.clear()
        self.cover_ka.clear()
        self.cover_kb.clear()
        self.cover_ea.clear()
        self.cover_eb.clear()
        self.cover_version += 1
        if len(self.flexes) > 0:
            return
        if not self._any_stiffness():
            return
        for f in range(len(self.shells)):
            for i in range(self.shells[f].shell.nvert):
                if self.shells[f].dofadr[i] >= 0:
                    self.cover_dof0.append(self.shells[f].dofadr[i])
        sort(self.cover_dof0)
        var blk = List[Int](length=nv, fill=-1)
        for k in range(len(self.cover_dof0)):
            blk[self.cover_dof0[k]] = k
        for f in range(len(self.shells)):
            var held = self._bend_in_factor(f, h, mass)
            for p in range(len(self.shells[f].shell.pair_a)):
                var da = self.shells[f].dofadr[self.shells[f].shell.pair_a[p]]
                var db = self.shells[f].dofadr[self.shells[f].shell.pair_b[p]]
                if da < 0 or db < 0:
                    continue
                self.cover_ka.append(blk[da])
                self.cover_kb.append(blk[db])
                if held:
                    self.cover_ea.append(blk[da])
                    self.cover_eb.append(blk[db])
            for e in range(self.shells[f].shell.edge_count()):
                var da = self.shells[f].dofadr[self.shells[f].shell.edge[2 * e]]
                var db = self.shells[f].dofadr[self.shells[f].shell.edge[2 * e + 1]]
                if da < 0 or db < 0:
                    continue
                self.cover_ea.append(blk[da])
                self.cover_eb.append(blk[db])

    def metric_row_D(self, row: Int) -> Float64:
        return self.mrow_D[row]

    def metric_row_bias(self, row: Int) -> Float64:
        return self.mrow_bias[row]

    def build_metric[
        DT: DType, D: DimsLike, BATCH: Int
    ](
        mut self, mut d: Data[DT, D, BATCH], mut m: Model[DT, D]
    ) raises:
        """The flexes' stiffness in the `discrete` metric, for the state the
        step starts from: per mode of each cell, `J = R' l` on the nodes'
        dofs, `D = h^2 + h*damping`, `bias = h (J . qvel) / D`
        (`flex/metric.mojo`)."""
        comptime assert BATCH == 1, "FlexWorld: one environment only"
        comptime S = Scalar[Self.DTYPE]
        var nv = d.dims.get_nv()
        var h = Float64(m.meta.data[MODEL_META_IDX_TIMESTEP])
        self.mrow_ptr = [0]
        self.mrow_idx.clear()
        self.mrow_val.clear()
        self.mrow_D.clear()
        self.mrow_bias.clear()
        self.mrow_n = 0
        self.mrow_nv = nv
        var vals = List[S]()
        var nodes = List[Int]()
        for f in range(len(self.flexes)):
            var nn = self.flexes[f].nodes.flex.node_count()
            var xn = List[S](length=3 * nn, fill=S(0))
            for i in range(nn):
                var qa = self.flexes[f].nodes.qadr[i]
                for r in range(3):
                    xn[3 * i + r] = self.flexes[f].nodes.flex.node0[3 * i + r] + S(
                        Float64(d.qpos.data[qa + r])
                    )
            flex_metric_rows_sparse[Self.DTYPE](
                self.flexes[f].nodes.flex, self.flexes[f].modes,
                self.flexes[f].mode_cell, xn, vals, nodes,
            )
            var npe = self.flexes[f].nodes.flex.nodes_per_cell()
            var dw = h * h + h * max(Float64(self.flexes[f].nodes.flex.damping), 0.0)
            if dw <= 0.0:
                raise Error("FlexWorld: a flex metric needs a positive timestep")
            # each row's non-zeros, ascending in dof: the nodes' dofs are
            # ascending in node order (one body per node, in order)
            for mo in range(len(self.flexes[f].mode_cell)):
                var jv = 0.0
                for n in range(npe):
                    var da = self.flexes[f].nodes.dofadr[nodes[mo * npe + n]]
                    for r in range(3):
                        var x = Float64(vals[mo * 3 * npe + 3 * n + r])
                        if x != 0.0:
                            self.mrow_idx.append(da + r)
                            self.mrow_val.append(x)
                            jv += x * Float64(d.qvel.data[da + r])
                for k in range(self.mrow_ptr[len(self.mrow_ptr) - 1] + 1, len(self.mrow_idx)):
                    if self.mrow_idx[k] <= self.mrow_idx[k - 1]:
                        raise Error(
                            "FlexWorld: a node's dofs are not after the previous"
                            " node's (the sparse rows need them ascending)"
                        )
                self.mrow_ptr.append(len(self.mrow_idx))
                self.mrow_D.append(dw)
                self.mrow_bias.append(h * jv / dw)
                self.mrow_n += 1
        # the shells: `(h^2 + h damping) K` as entries, `-h K qvel` as the
        # shift, K at the step's starting state
        self.ment_i.clear()
        self.ment_j.clear()
        self.ment_v.clear()
        self.mshift = List[Float64](length=nv if len(self.shells) > 0 else 0, fill=0.0)
        for f in range(len(self.shells)):
            self.shells[f].add_metric[DT, D, BATCH](
                d, h, self.ment_i, self.ment_j, self.ment_v, self.mshift
            )
        if self.cover_version == 0:
            # `dof_M0` of a vertex's slides: its body's mass
            var mass = List[Float64](length=nv, fill=0.0)
            for j in range(d.dims.get_njoint()):
                var jo = j * MODEL_JOINT_SIZE
                if Int(Float64(m.joints.data[jo + JOINT_IDX_TYPE])) == JNT_SLIDE:
                    var bo = Int(Float64(m.joints.data[jo + JOINT_IDX_BODY_ID])) * MODEL_BODY_SIZE
                    mass[Int(Float64(m.joints.data[jo + JOINT_IDX_DOF_ADR]))] = Float64(
                        m.bodies.data[bo + BODY_IDX_MASS]
                    )
            self._build_cover(nv, h, mass)

    def apply_passive[
        D: DimsLike, BATCH: Int
    ](mut self, mut d: Data[Self.DTYPE, D, BATCH]):
        """ADD every flex's elastic and damping force to `d.qfrc`; call it
        before `integ.step`, after the other writers of `qfrc`."""
        for f in range(len(self.flexes)):
            _ = apply_flex_passive[Self.DTYPE, D, BATCH](self.flexes[f].nodes, d)
        for f in range(len(self.shells)):
            self.shells[f].add_passive[D, BATCH](d)

    def _emit_contact[
        DT: DType, D: DimsLike, BATCH: Int
    ](
        mut self,
        mut d: Data[DT, D, BATCH],
        ncon: Int,
        mc: Int,
        con: FlexContact[Self.DTYPE],
        margin: Scalar[Self.DTYPE],
        par: Array[Scalar[Self.DTYPE], 12],
        bodies: List[Int],
        weights: List[Float64],
        bodies_b: List[Int] = List[Int](),
        weights_b: List[Float64] = List[Float64](),
        # side B a body (a geom of a moving body); -1 the world
        body_b: Int = -1,
        # the bodyflex signature it sorts by (`_mujoco_order`)
        key: Int = _SELF_CONTACT_KEY,
        # can side A's weights be negative (`flexHasSignedWeights`)?
        signed: Bool = False,
    ) raises -> Int:
        """Write one flex contact as contact `ncon`, its flex side a new
        side code over `bodies` with `weights`; returns `ncon + 1`. With
        `bodies_b`, side B is a flex too (a self-contact): a second code."""
        if ncon >= mc:
            raise Error(
                "FlexWorld: the flex contacts do not fit"
                " max_contacts"
            )
        var k = len(self.side_start) - 1
        for q in range(len(bodies)):
            self.side_bodies.append(bodies[q])
            self.side_weights.append(weights[q])
        self.side_start.append(len(self.side_bodies))
        self.side_signs.append(signed)
        var code_b = body_b
        if len(bodies_b) > 0:
            code_b = side_code(k + 1)
            for q in range(len(bodies_b)):
                self.side_bodies.append(bodies_b[q])
                self.side_weights.append(weights_b[q])
            self.side_start.append(len(self.side_bodies))
            self.side_signs.append(False)
        var o = ncon * CONTACT_SIZE
        for i in range(CONTACT_SIZE):
            d.contacts.data[o + i] = Scalar[DT](0)
        d.contacts.data[o + CONTACT_IDX_BODY_A] = Scalar[DT](side_code(k))
        d.contacts.data[o + CONTACT_IDX_BODY_B] = Scalar[DT](code_b)
        d.contacts.data[o + CONTACT_IDX_POS_X] = Scalar[DT](Float64(con.px))
        d.contacts.data[o + CONTACT_IDX_POS_Y] = Scalar[DT](Float64(con.py))
        d.contacts.data[o + CONTACT_IDX_POS_Z] = Scalar[DT](Float64(con.pz))
        d.contacts.data[o + CONTACT_IDX_NX] = Scalar[DT](Float64(con.nx))
        d.contacts.data[o + CONTACT_IDX_NY] = Scalar[DT](Float64(con.ny))
        d.contacts.data[o + CONTACT_IDX_NZ] = Scalar[DT](Float64(con.nz))
        d.contacts.data[o + CONTACT_IDX_DIST] = Scalar[DT](Float64(con.dist))
        d.contacts.data[o + CONTACT_IDX_INCLUDEMARGIN] = Scalar[DT](Float64(margin))
        d.contacts.data[o + CONTACT_IDX_CONDIM] = Scalar[DT](Float64(par[0]))
        d.contacts.data[o + CONTACT_IDX_FRICTION] = Scalar[DT](Float64(par[1]))
        d.contacts.data[o + CONTACT_IDX_FRICTION_SPIN] = Scalar[DT](Float64(par[2]))
        d.contacts.data[o + CONTACT_IDX_FRICTION_ROLL] = Scalar[DT](Float64(par[3]))
        d.contacts.data[o + CONTACT_IDX_SOLREF_0] = Scalar[DT](Float64(par[4]))
        d.contacts.data[o + CONTACT_IDX_SOLREF_1] = Scalar[DT](Float64(par[5]))
        for i in range(5):
            d.contacts.data[o + CONTACT_IDX_SOLIMP_0 + i] = Scalar[DT](Float64(par[6 + i]))
        self.ncon += 1
        self.con_key.append(key)
        return ncon + 1

    def _shell_contacts[
        DT: DType, D: DimsLike, BATCH: Int
    ](
        mut self, mut d: Data[DT, D, BATCH], m: Model[DT, D], ncon0: Int, mc: Int, ng: Int,
    ) raises -> Int:
        """Each shell against the world's geoms (`mjc_PlaneFlex`,
        `mjc_GeomElem` for a 2D flex): a plane against the vertices (a
        sphere of the flex's radius each, ALL of them: a shell is not
        reducible), a sphere, a box or a capsule against every triangle
        (`flex/tri.mojo`); a contact on a triangle weighs its three vertices
        by the point's barycentric weights (`simplexWeights`, uniform when
        they are not finite). Shell-major, then geom, then vertex or
        triangle order; `_mujoco_order` puts them in MuJoCo's order after."""
        comptime S = Scalar[Self.DTYPE]
        var ncon = ncon0
        var nbody = d.dims.get_nbody()
        var cons = List[FlexContact[Self.DTYPE]]()
        var xpos = List[S]()
        var vel = List[S]()
        var eaabb = List[S]()
        var elems = List[Int]()
        var keep = List[Bool]()
        # a contact's flex side, reused contact to contact
        var bodies = List[Int]()
        var ws = List[Float64]()
        if not self.geom_cache_ready:
            self._build_geom_cache[DT, D, BATCH](d, m, ng)
        for f in range(len(self.shells)):
            if len(self.shells[f].vert_body) == 0:
                continue
            self.shells[f].state[DT, D, BATCH](d, xpos, vel)
            var nel = self.shells[f].shell.elem_count()
            elem_aabbs[Self.DTYPE](self.shells[f].shell.elem, nel, xpos, self.shells[f].radius, eaabb)
            # ⚠ THE SHELL'S UNION BOX, from the bounds `geom_elem_leaf`'s
            # sphere test reads (`c - h`, `c + h`): a geom whose bounding
            # sphere is apart from it on an axis is apart from every
            # element's box there, so every leaf test would reject it. D0's
            # arm has 19 such geoms against 392 triangles (34 us a step).
            # Off when a bound is not finite (a NaN fails every comparison
            # of the leaf test, not of a min).
            var ulo = Array[S, 3](fill=S(0))
            var uhi = Array[S, 3](fill=S(0))
            var ubox = nel > 0
            if ubox:
                var ep = eaabb.unsafe_ptr()
                for j in range(3):
                    ulo[j] = ep[unsafe_offset=j] - ep[unsafe_offset=3 + j]
                    uhi[j] = ep[unsafe_offset=j] + ep[unsafe_offset=3 + j]
                for e in range(nel):
                    for j in range(3):
                        var a = ep[unsafe_offset=6 * e + j] - ep[unsafe_offset=6 * e + 3 + j]
                        var b = ep[unsafe_offset=6 * e + j] + ep[unsafe_offset=6 * e + 3 + j]
                        if not (a == a and b == b):
                            ubox = False
                        ulo[j] = ulo[j] if ulo[j] < a else a
                        uhi[j] = uhi[j] if uhi[j] > b else b
            # the geoms in `mj_collideTree`'s order (`_build_geom_cache`)
            var mid = self.shells[f].midphase
            for oi in range(len(self.shell_geom_order[f])):
                var g = self.shell_geom_order[f][oi]
                var go = g * MODEL_GEOM_SIZE
                var gtype = Int(Float64(m.geoms.data[go + GEOM_IDX_TYPE]))
                var gct = Int(Float64(m.geoms.data[go + GEOM_IDX_CONTYPE]))
                var gca = Int(Float64(m.geoms.data[go + GEOM_IDX_CONAFFINITY]))
                var collide = (gct & self.shells[f].conaffinity) != 0 or (
                    self.shells[f].contype & gca
                ) != 0
                if not collide:
                    continue
                var is_plane = gtype == GEOM_PLANE
                # a mesh is let through to the midphase's leaf tests: it is
                # refused only if it reaches an element (`mjc_ConvexElem`
                # against a triangle is not built)
                var is_mesh = gtype == GEOM_MESH
                if not (is_plane or is_mesh or gtype == GEOM_SPHERE or gtype == GEOM_BOX or gtype == GEOM_CAPSULE):
                    raise Error(
                        "FlexWorld: a shell against a geom other than a plane,"
                        " a sphere, a box, a capsule or a mesh is not built"
                    )
                var gbody = Int(Float64(m.geoms.data[go + GEOM_IDX_BODY]))
                # a plane of a body other than the world's: MuJoCo allows
                # it only on a STATIC body (a child of the world with no
                # joint, or a mocap body: "plane only allowed in static
                # bodies"). `mjc_PlaneFlex` reads its pose from
                # `geom_xpos`/`geom_xmat`, the body's pose now, as below;
                # side B is the body, the pair `(body, nbody + f)`.
                var pose = self._geom_world_pose[DT, D, BATCH](d, m, go)
                var pos = Array[S, 3](fill=S(0))
                for r in range(3):
                    pos[r] = pose[r]
                var qx = pose[3]
                var qy = pose[4]
                var qz = pose[5]
                var qw = pose[6]
                # the rotation, row-major: column c is the rotated axis c
                var mat = Array[S, 9](fill=S(0))
                for c in range(3):
                    var ax = quat_rotate[Self.DTYPE](
                        qx, qy, qz, qw,
                        S(1) if c == 0 else S(0), S(1) if c == 1 else S(0), S(1) if c == 2 else S(0),
                    )
                    mat[c] = ax[0]
                    mat[3 + c] = ax[1]
                    mat[6 + c] = ax[2]
                var margin = S(Float64(m.geoms.data[go + GEOM_IDX_MARGIN])) + self.shells[f].margin
                var gap = S(Float64(m.geoms.data[go + GEOM_IDX_GAP])) + self.shells[f].gap
                var rt = self.shells[f].radius
                cons.clear()
                if is_plane:
                    var nrm = Array[S, 3](fill=S(0))
                    nrm[0] = mat[2]
                    nrm[1] = mat[5]
                    nrm[2] = mat[8]
                    plane_flex_contacts[Self.DTYPE](pos, nrm, rt, margin + gap, xpos, cons)
                else:
                    var size = Array[S, 3](fill=S(0))
                    size[0] = S(Float64(m.geoms.data[go + GEOM_IDX_HALF_X]))
                    size[1] = S(Float64(m.geoms.data[go + GEOM_IDX_HALF_Y]))
                    size[2] = S(Float64(m.geoms.data[go + GEOM_IDX_HALF_Z]))
                    var gr = S(Float64(m.geoms.data[go + GEOM_IDX_RADIUS]))
                    # the geom's own box in its frame (`geom_aabb`) and its
                    # bounding sphere, for the midphase's leaf tests
                    var gbox = Array[S, 3](fill=S(0))
                    var gcen = Array[S, 3](fill=S(0))
                    if is_mesh:
                        # the box of its hull's vertices in its frame
                        # (`_build_geom_cache`)
                        if not self.mesh_box_ok[g]:
                            raise Error("FlexWorld: a mesh geom without its hull against a shell")
                        for k in range(3):
                            gcen[k] = self.mesh_box[6 * g + k]
                            gbox[k] = self.mesh_box[6 * g + 3 + k]
                    elif gtype == GEOM_BOX:
                        gbox = size.copy()
                    elif gtype == GEOM_SPHERE:
                        gbox[0] = gr
                        gbox[1] = gr
                        gbox[2] = gr
                    else:
                        gbox[0] = gr
                        gbox[1] = gr
                        gbox[2] = gr + S(Float64(m.geoms.data[go + GEOM_IDX_HALF_LENGTH]))
                    var rbound = S(Float64(m.geoms.data[go + GEOM_IDX_RBOUND]))
                    # the leaf test's sphere against the union box: the
                    # same `bound` (`rbound + (margin + gap)`) and tests
                    var mg = margin + gap
                    var bound = rbound + mg
                    var apart = False
                    if ubox:
                        for j in range(3):
                            if pos[j] + bound < ulo[j] or pos[j] - bound > uhi[j]:
                                apart = True
                    for t in range(0 if apart else nel):
                        # `mj_collideTree`'s leaf tests: the geom's bounding
                        # sphere, then its box, against the element's box;
                        # without the midphase, `mjc_GeomElem`'s own sphere
                        # test alone
                        if not geom_elem_leaf[Self.DTYPE](pos, mat, gbox, rbound, eaabb, t, margin + gap, mid, gcen):
                            continue
                        if is_mesh:
                            raise Error(
                                "FlexWorld: a mesh geom reaches a shell's triangle (it passes the"
                                " midphase); a mesh against a triangle is not built"
                            )
                        # `mjc_GeomElem`: no contact of a triangle with a
                        # vertex on the geom's body (a pinned vertex is on
                        # the world)
                        var on_geom_body = False
                        for i in range(3):
                            if self.shells[f].vert_body[self.shells[f].shell.elem[3 * t + i]] == gbody:
                                on_geom_body = True
                        if on_geom_body:
                            continue
                        var tv = Array[Array[S, 3], 3](fill=Array[S, 3](fill=S(0)))
                        for i in range(3):
                            var v = self.shells[f].shell.elem[3 * t + i]
                            for k in range(3):
                                tv[i][k] = xpos[3 * v + k]
                        if gtype == GEOM_SPHERE:
                            _ = sphere_triangle[Self.DTYPE](t, margin + gap, pos, gr, tv[0], tv[1], tv[2], rt, cons)
                        else:
                            var has_nbr = Array[Bool, 3](fill=False)
                            var active = Array[Bool, 3](fill=False)
                            var own = Array[Bool, 3](fill=False)
                            var nbr = Array[S, 9](fill=S(0))
                            for i in range(3):
                                var v = self.shells[f].shell.nbr[3 * t + i]
                                if v < 0:
                                    continue
                                has_nbr[i] = True
                                active[i] = self.shells[f].vert_body[v] != gbody
                                own[i] = self.shells[f].shell.own[3 * t + i]
                                for k in range(3):
                                    nbr[3 * i + k] = xpos[3 * v + k]
                            if gtype == GEOM_BOX:
                                _ = box_triangle[Self.DTYPE](
                                    t, margin + gap, pos, mat, size, tv[0], tv[1], tv[2], rt, has_nbr, nbr, cons
                                )
                            else:
                                var glen = S(Float64(m.geoms.data[go + GEOM_IDX_HALF_LENGTH]))
                                _ = capsule_triangle[Self.DTYPE](
                                    t, margin + gap, pos, mat, gr, glen, tv[0], tv[1], tv[2], rt, has_nbr, nbr,
                                    active, own, cons,
                                )
                if len(cons) > self.ncand:
                    self.ncand = len(cons)
                if not is_plane and len(cons) > 1:
                    elems.clear()
                    for c in range(len(cons)):
                        elems.append(cons[c].vert)
                    var round = S(-1)
                    if gtype == GEOM_SPHERE or gtype == GEOM_CAPSULE:
                        round = S(Float64(m.geoms.data[go + GEOM_IDX_RADIUS]))
                    if dedup_flex_contacts[Self.DTYPE](
                        cons, elems, self.shells[f].shell.elem, 3, xpos, rt,
                        List[Int](), List[Int](), 3, List[S](), S(0),
                        False, False, True, S(0), round, keep,
                    ) > 0:
                        keep_flex_contacts[Self.DTYPE](cons, keep)
                var par = mix_contact_params[Self.DTYPE](
                    Int(Float64(m.geoms.data[go + GEOM_IDX_PRIORITY])),
                    Int(Float64(m.geoms.data[go + GEOM_IDX_CONDIM])),
                    S(Float64(m.geoms.data[go + GEOM_IDX_FRICTION])),
                    S(Float64(m.geoms.data[go + GEOM_IDX_FRICTION_SPIN])),
                    S(Float64(m.geoms.data[go + GEOM_IDX_FRICTION_ROLL])),
                    S(Float64(m.geoms.data[go + GEOM_IDX_SOLREF_0])),
                    S(Float64(m.geoms.data[go + GEOM_IDX_SOLREF_0 + 1])),
                    S(Float64(m.geoms.data[go + GEOM_IDX_SOLIMP_0])),
                    S(Float64(m.geoms.data[go + GEOM_IDX_SOLIMP_0 + 1])),
                    S(Float64(m.geoms.data[go + GEOM_IDX_SOLIMP_0 + 2])),
                    S(Float64(m.geoms.data[go + GEOM_IDX_SOLIMP_0 + 3])),
                    S(Float64(m.geoms.data[go + GEOM_IDX_SOLIMP_0 + 4])),
                    self.shells[f].priority,
                    self.shells[f].condim,
                    self.shells[f].friction[0],
                    self.shells[f].friction[1],
                    self.shells[f].friction[2],
                    self.shells[f].solref[0],
                    self.shells[f].solref[1],
                    self.shells[f].solimp[0],
                    self.shells[f].solimp[1],
                    self.shells[f].solimp[2],
                    self.shells[f].solimp[3],
                    self.shells[f].solimp[4],
                )
                if Int(Float64(par[0])) > 3:
                    raise Error("FlexWorld: a shell contact of condim above 3 is not built")
                for c in range(len(cons)):
                    bodies.clear()
                    ws.clear()
                    if is_plane:
                        if self.shells[f].vert_body[cons[c].vert] == 0:
                            raise Error(
                                "FlexWorld: a pinned vertex of a shell touching a plane is not built"
                            )
                        bodies.append(self.shells[f].vert_body[cons[c].vert])
                        ws.append(1.0)
                    else:
                        self._tri_side(f, cons[c].vert, cons[c], xpos, bodies, ws)
                    ncon = self._emit_contact[DT, D, BATCH](
                        d, ncon, mc, cons[c], margin, par, bodies, ws,
                        List[Int](), List[Float64](), gbody if gbody > 0 else -1,
                        bodyflex_signature(gbody, nbody + self.shell_mjid[f]),
                    )
        return ncon

    def _geom_world_pose[
        DT: DType, D: DimsLike, BATCH: Int
    ](self, d: Data[DT, D, BATCH], m: Model[DT, D], go: Int) -> Array[Scalar[Self.DTYPE], 7]:
        """The pose of the geom at `go` in the world now: its position, then
        its quaternion (x, y, z, w). A world geom's from the model; a geom of
        a moving body's from its body's `xpos`/`xquat`, as ordinary
        detection forms it (`_geom_world_pos`): the body's pose itself when
        the geom sits at the body's frame, else the body's pose composed
        with the geom's local one."""
        comptime S = Scalar[Self.DTYPE]
        var out = Array[S, 7](fill=S(0))
        out[0] = S(Float64(m.geoms.data[go + GEOM_IDX_POS_X]))
        out[1] = S(Float64(m.geoms.data[go + GEOM_IDX_POS_Y]))
        out[2] = S(Float64(m.geoms.data[go + GEOM_IDX_POS_Z]))
        var qx = S(Float64(m.geoms.data[go + GEOM_IDX_QUAT_X]))
        var qy = S(Float64(m.geoms.data[go + GEOM_IDX_QUAT_Y]))
        var qz = S(Float64(m.geoms.data[go + GEOM_IDX_QUAT_Z]))
        var qw = S(Float64(m.geoms.data[go + GEOM_IDX_QUAT_W]))
        var gbody = Int(Float64(m.geoms.data[go + GEOM_IDX_BODY]))
        if gbody > 0:
            var bp = Array[S, 3](fill=S(0))
            for r in range(3):
                bp[r] = S(Float64(d.xpos.data[3 * gbody + r]))
            var bqx = S(Float64(d.xquat.data[4 * gbody]))
            var bqy = S(Float64(d.xquat.data[4 * gbody + 1]))
            var bqz = S(Float64(d.xquat.data[4 * gbody + 2]))
            var bqw = S(Float64(d.xquat.data[4 * gbody + 3]))
            if (
                out[0] == S(0) and out[1] == S(0) and out[2] == S(0)
                and qx == S(0) and qy == S(0) and qz == S(0) and qw == S(1)
            ):
                for r in range(3):
                    out[r] = bp[r]
                qx = bqx
                qy = bqy
                qz = bqz
                qw = bqw
            else:
                var rp = gpu_quat_rotate(bqx, bqy, bqz, bqw, out[0], out[1], out[2])
                for r in range(3):
                    out[r] = bp[r] + rp[r]
                var wq = gpu_quat_mul(bqx, bqy, bqz, bqw, qx, qy, qz, qw)
                qx = wq[0]
                qy = wq[1]
                qz = wq[2]
                qw = wq[3]
        out[3] = qx
        out[4] = qy
        out[5] = qz
        out[6] = qw
        return out^

    def _build_mesh_tables[DT: DType, D: DimsLike](mut self, m: Model[DT, D]):
        """The model's mesh hull tables in this world's float type, once:
        the vertices, each vertex's first slot in the edge list (-1 without
        a graph), the edge slots (-1 terminated runs)."""
        comptime S = Scalar[Self.DTYPE]
        self.mesh_v = List[S](capacity=len(m.mesh_verts.data))
        for k in range(len(m.mesh_verts.data)):
            self.mesh_v.append(S(Float64(m.mesh_verts.data[k])))
        self.mesh_ea = List[S](capacity=len(m.mesh_vert_edgeadr.data))
        for k in range(len(m.mesh_vert_edgeadr.data)):
            self.mesh_ea.append(S(Float64(m.mesh_vert_edgeadr.data[k])))
        self.mesh_e = List[S](capacity=len(m.mesh_edges.data))
        for k in range(len(m.mesh_edges.data)):
            self.mesh_e.append(S(Float64(m.mesh_edges.data[k])))
        self.mesh_tables_ready = True

    def _build_geom_cache[
        DT: DType, D: DimsLike, BATCH: Int
    ](mut self, d: Data[DT, D, BATCH], m: Model[DT, D], ng: Int):
        """The model constants of `_shell_contacts`, once. Each shell's
        geoms in its walk order: body by body, and with the midphase the
        planes of a body before its other geoms. Each mesh geom's hull box
        from its vertices (centre and half sizes, in the geom's frame)."""
        comptime S = Scalar[Self.DTYPE]
        self.shell_geom_order = List[List[Int]]()
        for f in range(len(self.shells)):
            var mid = self.shells[f].midphase
            var order = List[Int]()
            for b in range(d.dims.get_nbody()):
                for ps in range(2 if mid else 1):
                    for g2 in range(ng):
                        var go2 = g2 * MODEL_GEOM_SIZE
                        if Int(Float64(m.geoms.data[go2 + GEOM_IDX_BODY])) != b:
                            continue
                        var isp = Int(Float64(m.geoms.data[go2 + GEOM_IDX_TYPE])) == GEOM_PLANE
                        if mid and isp != (ps == 0):
                            continue
                        order.append(g2)
            self.shell_geom_order.append(order^)
        self.mesh_box = List[S](length=6 * ng, fill=S(0))
        self.mesh_box_ok = List[Bool](length=ng, fill=False)
        for g in range(ng):
            var go = g * MODEL_GEOM_SIZE
            if Int(Float64(m.geoms.data[go + GEOM_IDX_TYPE])) != GEOM_MESH:
                continue
            var mid_ = Int(Float64(m.geoms.data[go + GEOM_IDX_MESH_ID]))
            if mid_ < 0:
                continue
            var va = Int(Float64(m.mesh_meta.data[mid_ * MODEL_MESH_META_SIZE + MESH_META_IDX_VERTADR]))
            var vn = Int(Float64(m.mesh_meta.data[mid_ * MODEL_MESH_META_SIZE + MESH_META_IDX_VERTNUM]))
            for k in range(3):
                var lo = S(Float64(m.mesh_verts.data[3 * va + k]))
                var hi = lo
                for v in range(1, vn):
                    var x = S(Float64(m.mesh_verts.data[3 * (va + v) + k]))
                    lo = lo if lo < x else x
                    hi = hi if hi > x else x
                self.mesh_box[6 * g + k] = S(0.5) * (hi + lo)
                self.mesh_box[6 * g + 3 + k] = S(0.5) * (hi - lo)
            self.mesh_box_ok[g] = True
        self.geom_cache_ready = True

    def _tri_side(
        self,
        f: Int,
        t: Int,
        con: FlexContact[Self.DTYPE],
        xpos: List[Scalar[Self.DTYPE]],
        mut bodies: List[Int],
        mut ws: List[Float64],
    ):
        """Shell `f`'s triangle `t` as a contact side at the contact's
        position: its three vertices' bodies, by the barycentric weights of
        the triangle's point closest to it (`mj_elemVertWeight`,
        `simplexWeights`), uniform when they are not finite."""
        comptime S = Scalar[Self.DTYPE]
        var p = Array[S, 3](fill=S(0))
        p[0] = con.px
        p[1] = con.py
        p[2] = con.pz
        var tv = Array[Array[S, 3], 3](fill=Array[S, 3](fill=S(0)))
        for i in range(3):
            var v = self.shells[f].shell.elem[3 * t + i]
            for k in range(3):
                tv[i][k] = xpos[3 * v + k]
        var w = tri_weights[Self.DTYPE](p, tv[0], tv[1], tv[2])
        var bad = False
        for i in range(3):
            if not (w[i] == w[i]) or abs(Float64(w[i])) > 1e300:
                bad = True
        for i in range(3):
            bodies.append(self.shells[f].vert_body[self.shells[f].shell.elem[3 * t + i]])
            ws.append(1.0 / 3.0 if bad else Float64(w[i]))

    def _shell_pair_contacts[
        DT: DType, D: DimsLike, BATCH: Int
    ](
        mut self,
        mut d: Data[DT, D, BATCH],
        ncon0: Int,
        mc: Int,
        ccd_tol: Scalar[Self.DTYPE],
        ccd_iter: Int,
    ) raises -> Int:
        """Two shells against each other (G6e3; MuJoCo's flex : flex
        bodyflex pair). For each pair f1 < f2 whose bitmasks let them
        collide (`canCollide2`: `contype` of one against `conaffinity` of
        the other), every element pair (e1 of f1, e2 of f2) in (e1, e2)
        order, as `mj_collideTree` sorts its candidates (`pairSort`): the
        boxes within margin (`filterBox`, the margin the sum of the two
        flexes' margins plus their gaps), no vertex of one on the body of a
        vertex of the other (two pinned vertices are both on the world),
        then the two triangles with that margin (`mjc_ElemElem`,
        `_elem_elem`), and one contact kept of those that neighbouring
        triangles share (`flex/dedup.mojo`). The parameters are the two
        flexes' mixed (`mj_contactParam(-1, -1, f1, f2)`), `includemargin`
        the margins' sum. Side A is element e2 of f2, side B element e1 of
        f1, as a self-contact's; the contacts sort by the pair's bodyflex
        signature (`nbody + f`, `_mujoco_order`)."""
        comptime S = Scalar[Self.DTYPE]
        var ncon = ncon0
        var nsh = len(self.shells)
        if nsh < 2:
            return ncon
        var nbody = d.dims.get_nbody()
        var xs = List[List[S]]()
        var boxes = List[List[S]]()
        for f in range(nsh):
            var xpos = List[S]()
            var vel = List[S]()
            var aabb = List[S]()
            if len(self.shells[f].vert_body) > 0:
                self.shells[f].state[DT, D, BATCH](d, xpos, vel)
                elem_aabbs[Self.DTYPE](
                    self.shells[f].shell.elem, self.shells[f].shell.elem_count(), xpos, self.shells[f].radius, aabb
                )
            xs.append(xpos^)
            boxes.append(aabb^)
        for f1 in range(nsh):
            for f2 in range(f1 + 1, nsh):
                if len(self.shells[f1].vert_body) == 0 or len(self.shells[f2].vert_body) == 0:
                    continue
                if (self.shells[f1].contype & self.shells[f2].conaffinity) == 0 and (
                    self.shells[f2].contype & self.shells[f1].conaffinity
                ) == 0:
                    continue
                var par: Array[S, 12]
                var margin: S
                var mg: S
                var r1: S
                var r2: S
                # copies: the loop below calls `self`'s mutating methods
                var el1: List[Int]
                var el2: List[Int]
                var vb1: List[Int]
                var vb2: List[Int]
                comptime if True:
                    ref s1 = self.shells[f1]
                    ref s2 = self.shells[f2]
                    margin = s1.margin + s2.margin
                    mg = margin + s1.gap + s2.gap
                    r1 = s1.radius
                    r2 = s2.radius
                    el1 = s1.shell.elem.copy()
                    el2 = s2.shell.elem.copy()
                    vb1 = s1.vert_body.copy()
                    vb2 = s2.vert_body.copy()
                    par = mix_contact_params[Self.DTYPE](
                        s1.priority, s1.condim, s1.friction[0], s1.friction[1], s1.friction[2],
                        s1.solref[0], s1.solref[1],
                        s1.solimp[0], s1.solimp[1], s1.solimp[2], s1.solimp[3], s1.solimp[4],
                        s2.priority, s2.condim, s2.friction[0], s2.friction[1], s2.friction[2],
                        s2.solref[0], s2.solref[1],
                        s2.solimp[0], s2.solimp[1], s2.solimp[2], s2.solimp[3], s2.solimp[4],
                    )
                if Int(Float64(par[0])) > 3:
                    raise Error("FlexWorld: a shell contact of condim above 3 is not built")
                var key = bodyflex_signature(nbody + self.shell_mjid[f1], nbody + self.shell_mjid[f2])
                var cons = List[FlexContact[Self.DTYPE]]()
                var first = List[Int]()
                var second = List[Int]()
                var n1 = len(el1) // 3
                var n2 = len(el2) // 3
                for e1 in range(n1):
                    for e2 in range(n2):
                        # `filterBox` with the pair's margin + gap
                        var apart = False
                        for j in range(3):
                            var c1 = boxes[f1][6 * e1 + j]
                            var h1 = boxes[f1][6 * e1 + 3 + j]
                            var c2 = boxes[f2][6 * e2 + j]
                            var h2 = boxes[f2][6 * e2 + 3 + j]
                            if c1 + h1 + mg < c2 - h2 or c2 + h2 + mg < c1 - h1:
                                apart = True
                        if apart:
                            continue
                        # no vertex of one on the body of a vertex of the other
                        var same = False
                        for i1 in range(3):
                            var b1 = vb1[el1[3 * e1 + i1]]
                            for i2 in range(3):
                                if b1 >= 0 and b1 == vb2[el2[3 * e2 + i2]]:
                                    same = True
                        if same:
                            continue
                        var con = FlexContact[Self.DTYPE](e2, S(0), S(0), S(0), S(0), S(0), S(0), S(0))
                        if _elem_elem[Self.DTYPE](
                            el1, e1, xs[f1], r1, el2, e2, xs[f2], r2, mg, ccd_tol, ccd_iter, self.scratch, con
                        ) == 0:
                            continue
                        cons.append(con)
                        first.append(e1)
                        second.append(e2)
                var keep = List[Bool]()
                _ = dedup_flex_contacts[Self.DTYPE](
                    cons, second, el2, 3, xs[f2], r2, first, el1, 3, xs[f1], r1,
                    True, False, True, S(0), S(-1), keep,
                )
                for c in range(len(cons)):
                    if not keep[c]:
                        continue
                    var ba = List[Int]()
                    var wa = List[Float64]()
                    var bb = List[Int]()
                    var wb = List[Float64]()
                    self._tri_side(f2, second[c], cons[c], xs[f2], ba, wa)
                    self._tri_side(f1, first[c], cons[c], xs[f1], bb, wb)
                    ncon = self._emit_contact[DT, D, BATCH](
                        d, ncon, mc, cons[c], margin, par, ba, wa, bb, wb, -1, key
                    )
                    self.npair_contacts += 1
        return ncon

    def _shell_self_contacts[
        DT: DType, D: DimsLike, BATCH: Int
    ](
        mut self,
        mut d: Data[DT, D, BATCH],
        ncon0: Int,
        mc: Int,
        ccd_tol: Scalar[Self.DTYPE],
        ccd_iter: Int,
    ) raises -> Int:
        """Each shell against itself, after every flex's contacts with the
        geoms, as `mj_collision` orders them: the candidate pairs of the SAP
        or of the direct path (`flex/selfcollide.mojo`), `mjc_ElemElem`'s
        filters, the two triangles (`_elem_elem`, margin 0, gap ignored),
        and one contact kept of those that neighbouring triangles share
        (`flex/dedup.mojo`). Side A is element 2 (MuJoCo's side 1), side B element 1;
        the normal points from B to A; `includemargin` 0."""
        comptime S = Scalar[Self.DTYPE]
        var ncon = ncon0
        var xpos = List[S]()
        var vel = List[S]()
        var aabb = List[S]()
        var pairs = List[Int]()
        var ebody = List[Int]()
        var box = List[S]()
        var active = List[Int]()
        while len(self.shell_sap_order) < 3 * len(self.shells):
            self.shell_sap_order.append(List[Int]())
        for f in range(len(self.shells)):
            if self.shells[f].selfcollide == SELF_NONE or len(self.shells[f].vert_body) == 0:
                continue
            if (self.shells[f].contype & self.shells[f].conaffinity) == 0:
                continue
            self.shells[f].state[DT, D, BATCH](d, xpos, vel)
            var nel = self.shells[f].shell.elem_count()
            var rt = self.shells[f].radius
            elem_aabbs[Self.DTYPE](self.shells[f].shell.elem, nel, xpos, rt, aabb)
            if self.shells[f].selfcollide == SELF_NARROW:
                direct_pairs(nel, pairs)
            else:
                # ⚠ ONE ORDER PER AXIS. A square sheet's largest axis flips
                # between two from one step to the next; sorting from the
                # other axis's order was a full insertion sort, ~220 us, on
                # 166 of D0's first 1000 steps (37 us a step on average)
                var axis = sap_axis[Self.DTYPE](aabb, nel)
                elem_bodies(self.shells[f].shell.elem, nel, self.shells[f].vert_body, ebody)
                # the SAP's pairs come filtered (`mjc_ElemElem`'s tests)
                sap_pairs[Self.DTYPE](
                    aabb, nel, axis, ebody, pairs, self.shell_sap_order[3 * f + axis], box, active
                )
            # `mj_contactParam(-1, -1, f, f)`: the flex's own, mixed with itself
            var par = mix_contact_params[Self.DTYPE](
                self.shells[f].priority,
                self.shells[f].condim,
                self.shells[f].friction[0],
                self.shells[f].friction[1],
                self.shells[f].friction[2],
                self.shells[f].solref[0],
                self.shells[f].solref[1],
                self.shells[f].solimp[0],
                self.shells[f].solimp[1],
                self.shells[f].solimp[2],
                self.shells[f].solimp[3],
                self.shells[f].solimp[4],
                self.shells[f].priority,
                self.shells[f].condim,
                self.shells[f].friction[0],
                self.shells[f].friction[1],
                self.shells[f].friction[2],
                self.shells[f].solref[0],
                self.shells[f].solref[1],
                self.shells[f].solimp[0],
                self.shells[f].solimp[1],
                self.shells[f].solimp[2],
                self.shells[f].solimp[3],
                self.shells[f].solimp[4],
            )
            if Int(Float64(par[0])) > 3:
                raise Error("FlexWorld: a shell contact of condim above 3 is not built")
            var cons = List[FlexContact[Self.DTYPE]]()
            var first = List[Int]()
            var second = List[Int]()
            for q in range(len(pairs) // 2):
                var e1 = pairs[2 * q]
                var e2 = pairs[2 * q + 1]
                if self.shells[f].selfcollide == SELF_NARROW and not elem_pair_kept[
                    Self.DTYPE
                ](aabb, self.shells[f].shell.elem, self.shells[f].vert_body, e1, e2):
                    continue
                var con = FlexContact[Self.DTYPE](e2, S(0), S(0), S(0), S(0), S(0), S(0), S(0))
                if _elem_elem[Self.DTYPE](
                    self.shells[f].shell.elem, e1, xpos, rt, self.shells[f].shell.elem, e2, xpos, rt,
                    S(0), ccd_tol, ccd_iter, self.scratch, con,
                ) == 0:
                    continue
                cons.append(con)
                first.append(e1)
                second.append(e2)
            var keep = List[Bool]()
            _ = dedup_flex_contacts[Self.DTYPE](
                cons, second, self.shells[f].shell.elem, 3, xpos, rt,
                first, self.shells[f].shell.elem, 3, xpos, rt,
                True, True, True, S(0), S(-1), keep,
            )
            for c in range(len(cons)):
                if not keep[c]:
                    continue
                var ba = List[Int]()
                var wa = List[Float64]()
                var bb = List[Int]()
                var wb = List[Float64]()
                self._tri_side(f, second[c], cons[c], xpos, ba, wa)
                self._tri_side(f, first[c], cons[c], xpos, bb, wb)
                ncon = self._emit_contact[DT, D, BATCH](
                    d, ncon, mc, cons[c], S(0), par, ba, wa, bb, wb, -1, _SELF_CONTACT_KEY
                )
                self.self_pairs.append(first[c])
                self.self_pairs.append(second[c])
                self.nself += 1
        return ncon

    def _mujoco_order[
        DT: DType, D: DimsLike, BATCH: Int
    ](self, mut d: Data[DT, D, BATCH], nrig: Int, ncon: Int) raises:
        """Put contacts `0 .. ncon` in MuJoCo's order. `mj_collision` walks
        the broadphase's bodyflex pairs sorted by signature
        (`bodyflex_signature`, a flex being `nbody + f`) and emits each
        pair's contacts in turn, then the flexes' self-contacts. The rigid
        contacts `0 .. nrig` are already in that order
        (`collision/contact_order.mojo`); the flex contacts come in
        `self.con_key` per contact, shell-major. Both runs are sorted
        STABLY by signature (a pair's contacts keep the order they were
        found in) and merged; a rigid and a flex pair never share one."""
        var nf = ncon - nrig
        if nf == 0:
            return
        if len(self.con_key) != nf:
            raise Error("FlexWorld: a flex contact without its sort key")
        # the flex contacts, sorted stably by key (insertion: near-sorted)
        var fo = List[Int](capacity=nf)
        for i in range(nf):
            var j = len(fo)
            fo.append(i)
            while j > 0 and self.con_key[fo[j - 1]] > self.con_key[i]:
                fo[j] = fo[j - 1]
                j -= 1
            fo[j] = i
        # the rigid ones' signatures (the world spelled -1 or 0)
        var rk = List[Int](capacity=nrig)
        for c in range(nrig):
            var a = Int(Float64(d.contacts.data[c * CONTACT_SIZE + CONTACT_IDX_BODY_A]))
            var b = Int(Float64(d.contacts.data[c * CONTACT_SIZE + CONTACT_IDX_BODY_B]))
            rk.append(bodyflex_signature(a if a > 0 else 0, b if b > 0 else 0))
        var perm = List[Int](capacity=ncon)
        var i = 0
        var j = 0
        while i < nrig or j < nf:
            if j >= nf or (i < nrig and rk[i] <= self.con_key[fo[j]]):
                perm.append(i)
                i += 1
            else:
                perm.append(nrig + fo[j])
                j += 1
        var same = True
        for c in range(ncon):
            if perm[c] != c:
                same = False
                break
        if same:
            return
        var tmp = List[Scalar[DT]](capacity=ncon * CONTACT_SIZE)
        for k in range(ncon * CONTACT_SIZE):
            tmp.append(d.contacts.data[k])
        for c in range(ncon):
            for t in range(CONTACT_SIZE):
                d.contacts.data[c * CONTACT_SIZE + t] = tmp[perm[c] * CONTACT_SIZE + t]

    def after_detection[
        DT: DType, D: DimsLike, BATCH: Int
    ](
        mut self, mut d: Data[DT, D, BATCH], mut m: Model[DT, D]
    ) raises:
        comptime assert BATCH == 1, "FlexWorld: one environment only"
        comptime S = Scalar[Self.DTYPE]
        self.side_start.clear()
        self.side_start.append(0)
        self.side_bodies.clear()
        self.side_weights.clear()
        self.side_signs.clear()
        self.ncon = 0
        self.ncand = 0
        self.con_key.clear()
        self.self_pairs.clear()
        self.nself = 0
        self.npair_contacts = 0
        self.nflat = 0
        # `opt.ccd_tolerance` and `opt.ccd_iterations`, as the narrow phase
        # reads them
        var ccd_tol = S(Float64(m.meta.data[MODEL_META_IDX_CCD_TOLERANCE]))
        if ccd_tol <= S(0):
            ccd_tol = S(MJ_CCD_TOLERANCE)
        var ccd_iter = Int(Float64(m.meta.data[MODEL_META_IDX_CCD_ITERATIONS]))
        if ccd_iter < 1:
            ccd_iter = MJ_CCD_ITERATIONS
        var mc = d.dims.get_max_contacts()
        var ng = d.dims.get_ngeom()
        var ncon = Int(Float64(d.meta.data[META_IDX_NUM_CONTACTS]))
        var nrig = ncon
        var nbody = d.dims.get_nbody()
        var cons = List[FlexContact[Self.DTYPE]]()
        var node = List[Int]()
        var weight = List[S]()
        for f in range(len(self.flexes)):
            var order = self.flexes[f].nodes.flex.order
            var cx = self.flexes[f].nodes.flex.cx
            var cy = self.flexes[f].nodes.flex.cy
            var cz = self.flexes[f].nodes.flex.cz
            var nn = self.flexes[f].nodes.flex.node_count()
            var nvert = len(self.flexes[f].vertcell)
            # the nodes of the state the step starts from, then the vertices
            var xn = List[S](length=3 * nn, fill=S(0))
            for i in range(nn):
                var qa = self.flexes[f].nodes.qadr[i]
                for r in range(3):
                    xn[3 * i + r] = self.flexes[f].nodes.flex.node0[3 * i + r] + S(
                        Float64(d.qpos.data[qa + r])
                    )
            var vx = List[S](length=3 * nvert, fill=S(0))
            flex_interp_vertices[Self.DTYPE](
                order, cx, cy, cz, self.flexes[f].vert0, self.flexes[f].vertcell, xn, vx
            )
            for g in range(ng):
                var go = g * MODEL_GEOM_SIZE
                var gtype = Int(Float64(m.geoms.data[go + GEOM_IDX_TYPE]))
                var gct = Int(Float64(m.geoms.data[go + GEOM_IDX_CONTYPE]))
                var gca = Int(Float64(m.geoms.data[go + GEOM_IDX_CONAFFINITY]))
                var collide = (gct & self.flexes[f].conaffinity) != 0 or (
                    self.flexes[f].contype & gca
                ) != 0
                var is_plane = gtype == GEOM_PLANE
                var is_round = gtype == GEOM_SPHERE or gtype == GEOM_CAPSULE
                var is_convex = convex_elem_supported(gtype)
                # a mesh by the convex routine on its hull (`mjc_ConvexElem`)
                var is_mesh = gtype == GEOM_MESH
                if is_mesh:
                    is_convex = True
                if collide and not (is_plane or is_round or is_convex):
                    raise Error(
                        "FlexWorld: a mesh or a height field against a flex"
                        " is not built"
                    )
                if (is_plane or is_round or is_convex) and collide:
                    # a geom of a moving body (the SO-101's jaws): its pose
                    # from its body now; side B of the contact is the body,
                    # and its contacts sort by the pair `(body, nbody + f)`
                    # (MuJoCo's broadphase, `bfsort`), each geom's together
                    # in geom order within its body (one filter group a
                    # geom: `geomGroup`)
                    var gbody = Int(Float64(m.geoms.data[go + GEOM_IDX_BODY]))
                    var pose = self._geom_world_pose[DT, D, BATCH](d, m, go)
                    var pos = Array[S, 3](fill=S(0))
                    for r in range(3):
                        pos[r] = pose[r]
                    var nq = quat_rotate[Self.DTYPE](
                        pose[3], pose[4], pose[5], pose[6], S(0), S(0), S(1),
                    )
                    var nrm = Array[S, 3](fill=S(0))
                    nrm[0] = nq[0]
                    nrm[1] = nq[1]
                    nrm[2] = nq[2]
                    # MuJoCo adds the two margins and the two gaps
                    var margin = S(
                        Float64(m.geoms.data[go + GEOM_IDX_MARGIN])
                    ) + self.flexes[f].margin
                    var gap = S(
                        Float64(m.geoms.data[go + GEOM_IDX_GAP])
                    ) + self.flexes[f].gap
                    # ⚠ MuJoCo 4 DETECTS within `margin + gap` and the row acts
                    # from `margin`: `includemargin` is the margin, and a
                    # contact between the two is recorded and excluded. (Until
                    # 3.x it detected within the margin and acted from
                    # `margin - gap`; written that way first, the gate's
                    # margin-and-gap case lost a contact at step 191.)
                    if is_plane:
                        plane_flex_contacts[Self.DTYPE](
                            pos, nrm, self.flexes[f].radius, margin + gap, vx, cons
                        )
                    else:
                        # every active tetrahedron, in element order,
                        # against the geom (`mjc_GeomElem`): a sphere or a
                        # capsule or a box by its closed form, and by the convex
                        # routine when that gives up on a flat tetrahedron;
                        # a cylinder, an ellipsoid by the convex routine.
                        # The contacts neighbours share are then merged
                        # (`flex/dedup.mojo`). `vert` of the contact holds the ELEMENT
                        cons.clear()
                        var gq = Array[S, 4](fill=S(0))
                        for r in range(4):
                            gq[r] = pose[3 + r]
                        var ghx = S(Float64(m.geoms.data[go + GEOM_IDX_HALF_X]))
                        var ghy = S(Float64(m.geoms.data[go + GEOM_IDX_HALF_Y]))
                        var ghz = S(Float64(m.geoms.data[go + GEOM_IDX_HALF_Z]))
                        var glen = S(0)
                        if gtype != GEOM_SPHERE:
                            glen = S(
                                Float64(m.geoms.data[go + GEOM_IDX_HALF_LENGTH])
                            )
                        var gr = S(Float64(m.geoms.data[go + GEOM_IDX_RADIUS]))
                        var pa = Array[S, 3](fill=S(0))
                        var pb = Array[S, 3](fill=S(0))
                        for r in range(3):
                            pa[r] = pos[r] - nrm[r] * glen
                            pb[r] = pos[r] + nrm[r] * glen
                        # a box's rotation, row-major
                        var box_mat = Array[S, 9](fill=S(0))
                        for c in range(3):
                            var ax = quat_rotate[Self.DTYPE](
                                pose[3], pose[4], pose[5], pose[6],
                                S(1) if c == 0 else S(0), S(1) if c == 1 else S(0), S(1) if c == 2 else S(0),
                            )
                            box_mat[c] = ax[0]
                            box_mat[3 + c] = ax[1]
                            box_mat[6 + c] = ax[2]
                        var box_size = Array[S, 3](fill=S(0))
                        box_size[0] = ghx
                        box_size[1] = ghy
                        box_size[2] = ghz
                        for e in range(len(self.flexes[f].elemlayer)):
                            if self.flexes[f].elemlayer[e] < self.flexes[f].activelayers:
                                var tet = Array[S, 12](fill=S(0))
                                for i in range(4):
                                    var vi = self.flexes[f].elem[4 * e + i]
                                    for k in range(3):
                                        tet[3 * i + k] = vx[3 * vi + k]
                                var con = FlexContact[Self.DTYPE](
                                    e, S(0), S(0), S(0), S(0), S(0), S(0), S(0)
                                )
                                var n = -1
                                if is_round:
                                    n = capsule_tetrahedron[Self.DTYPE](
                                        pa, pb, gr, tet, self.flexes[f].radius,
                                        margin + gap, con,
                                    )
                                    if n < 0:
                                        self.nflat += 1
                                elif gtype == GEOM_BOX:
                                    n = box_tetrahedron[Self.DTYPE](
                                        pos, box_mat, box_size, tet, self.flexes[f].radius, margin + gap, con,
                                    )
                                    if n < 0:
                                        self.nflat += 1
                                if is_mesh:
                                    var mid = Int(Float64(m.geoms.data[go + GEOM_IDX_MESH_ID]))
                                    if mid < 0:
                                        raise Error("FlexWorld: a mesh geom without a mesh")
                                    if not self.mesh_tables_ready:
                                        self._build_mesh_tables[DT, D](m)
                                    var mo = mid * MODEL_MESH_META_SIZE
                                    var mva = Int(Float64(m.mesh_meta.data[mo + MESH_META_IDX_VERTADR]))
                                    var mnv = Int(Float64(m.mesh_meta.data[mo + MESH_META_IDX_VERTNUM]))
                                    var tv = TileTensor(
                                        ptr=rebind[Pointer[S, MutAnyOrigin]](self.mesh_v.unsafe_ptr()),
                                        layout=rl2(len(self.mesh_v) // 3, 3),
                                    )
                                    var tea = TileTensor(
                                        ptr=rebind[Pointer[S, MutAnyOrigin]](self.mesh_ea.unsafe_ptr()),
                                        layout=rl1(len(self.mesh_ea)),
                                    )
                                    var te = TileTensor(
                                        ptr=rebind[Pointer[S, MutAnyOrigin]](self.mesh_e.unsafe_ptr()),
                                        layout=rl1(len(self.mesh_e)),
                                    )
                                    n = convex_tetrahedron_mesh[Self.DTYPE](
                                        pos, gq, tv, tea, te, mva, mnv,
                                        tet, self.flexes[f].radius, margin + gap,
                                        ccd_tol, ccd_iter, self.scratch, con,
                                    )
                                elif n < 0:
                                    n = convex_tetrahedron[Self.DTYPE](
                                        gtype, pos, gq, gr, glen, ghx, ghy, ghz,
                                        tet, self.flexes[f].radius, margin + gap,
                                        ccd_tol, ccd_iter, self.scratch, con,
                                    )
                                if n == 1:
                                    cons.append(con)
                    if len(cons) > self.ncand:
                        self.ncand = len(cons)
                    if not is_plane and len(cons) > 1:
                        var elems = List[Int](capacity=len(cons))
                        for c in range(len(cons)):
                            elems.append(cons[c].vert)
                        var keep = List[Bool]()
                        if dedup_flex_contacts[Self.DTYPE](
                            cons, elems, self.flexes[f].elem, 4, vx, self.flexes[f].radius,
                            List[Int](), List[Int](), 4, List[S](), S(0),
                            False, False, False, ccd_tol, S(-1), keep,
                        ) > 0:
                            keep_flex_contacts[Self.DTYPE](cons, keep)
                    reduce_flex_contacts[Self.DTYPE](cons)
                    var par = mix_contact_params[Self.DTYPE](
                        Int(Float64(m.geoms.data[go + GEOM_IDX_PRIORITY])),
                        Int(Float64(m.geoms.data[go + GEOM_IDX_CONDIM])),
                        S(Float64(m.geoms.data[go + GEOM_IDX_FRICTION])),
                        S(Float64(m.geoms.data[go + GEOM_IDX_FRICTION_SPIN])),
                        S(Float64(m.geoms.data[go + GEOM_IDX_FRICTION_ROLL])),
                        S(Float64(m.geoms.data[go + GEOM_IDX_SOLREF_0])),
                        S(Float64(m.geoms.data[go + GEOM_IDX_SOLREF_0 + 1])),
                        S(Float64(m.geoms.data[go + GEOM_IDX_SOLIMP_0])),
                        S(Float64(m.geoms.data[go + GEOM_IDX_SOLIMP_0 + 1])),
                        S(Float64(m.geoms.data[go + GEOM_IDX_SOLIMP_0 + 2])),
                        S(Float64(m.geoms.data[go + GEOM_IDX_SOLIMP_0 + 3])),
                        S(Float64(m.geoms.data[go + GEOM_IDX_SOLIMP_0 + 4])),
                        self.flexes[f].priority,
                        self.flexes[f].condim,
                        self.flexes[f].friction[0],
                        self.flexes[f].friction[1],
                        self.flexes[f].friction[2],
                        self.flexes[f].solref[0],
                        self.flexes[f].solref[1],
                        self.flexes[f].solimp[0],
                        self.flexes[f].solimp[1],
                        self.flexes[f].solimp[2],
                        self.flexes[f].solimp[3],
                        self.flexes[f].solimp[4],
                    )
                    if Int(Float64(par[0])) > 3:
                        raise Error(
                            "FlexWorld: a flex contact of condim above 3 is"
                            " not built (a vertex has no rotation)"
                        )
                    for c in range(len(cons)):
                        if is_plane:
                            flex_vertex_weights[Self.DTYPE](
                                order, cx, cy, cz, self.flexes[f].vert0,
                                cons[c].vert, node, weight,
                                self.flexes[f].vertcell[cons[c].vert],
                            )
                        else:
                            var el = cons[c].vert
                            flex_elem_weights[Self.DTYPE](
                                order, cx, cy, cz, self.flexes[f].vert0, vx,
                                self.flexes[f].elem[4 * el],
                                self.flexes[f].elem[4 * el + 1],
                                self.flexes[f].elem[4 * el + 2],
                                self.flexes[f].elem[4 * el + 3],
                                cons[c].px, cons[c].py, cons[c].pz, node, weight,
                                self.flexes[f].nodes.flex.empty,
                            )
                        var bodies = List[Int]()
                        var ws = List[Float64]()
                        for q in range(len(node)):
                            bodies.append(self.flexes[f].node_body[node[q]])
                            ws.append(Float64(weight[q]))
                        ncon = self._emit_contact[DT, D, BATCH](
                            d, ncon, mc, cons[c], margin, par, bodies, ws,
                            List[Int](), List[Float64](), gbody if gbody > 0 else -1,
                            bodyflex_signature(gbody, nbody + self.flex_mjid[f]),
                            signed=order >= 2,
                        )
        ncon = self._shell_contacts[DT, D, BATCH](d, m, ncon, mc, ng)
        ncon = self._shell_pair_contacts[DT, D, BATCH](d, ncon, mc, ccd_tol, ccd_iter)
        ncon = self._shell_self_contacts[DT, D, BATCH](d, ncon, mc, ccd_tol, ccd_iter)
        self._mujoco_order[DT, D, BATCH](d, nrig, ncon)
        d.meta.data[META_IDX_NUM_CONTACTS] = Scalar[DT](ncon)
