"""A flex from an MJCF file, with no MuJoCo in the loop.

The loader expands every supported `<flexcomp>` into its node bodies
(`parser/flexcomp.expand_flexcomps`, called by `expand_mjcf`), so the model
the rest of the loader builds has the nodes as ordinary bodies on three
slides. The flex itself (its cells, stiffness, vertices, tetrahedra, contact
parameters) is not in `Model`: it lives in the integrator's `FlexWorld`,
and this module fills it from the same `<flexcomp>` elements:

    var src = read_model_source(path)                  # bodies for the nodes
    var fmd = parse_xml_full(src[0], src[1])
    ...build dims, Model, Data, the integrator with FLEX=FlexWorld[DT]...
    var specs = flexcomps_of_mjcf(raw_text, base_dir)  # the same elements
    add_flexes[DT, DynDims](integ.flex, specs, fmd, m, dims)

⚠ `flexcomps_of_mjcf` TAKES THE RAW TEXT. `runtime_load.read_model_source`
returns the text already through `expand_mjcf`, its `<flexcomp>` elements
replaced by their node bodies: handed that, it finds no flex, and the model
steps its nodes as unconnected bodies.

`add_flexes` compiles each spec again (the compilation is a pure function
of the element), finds each node's body by MuJoCo's name for it
(`name_i_j_k`), and checks what the rest of the flex code assumes: the body
hangs on the world by three slides along x, y and z, in that order.

Gate: `tests/physics3d/test_flex_load_vs_mujoco.mojo`.
"""

from ..fields import Model, DimsLike
from ..joint_types import JNT_SLIDE
from ..parser.flat_model import FlatModelDef
from ..parser.flexcomp import (
    FlexcompSpec,
    compile_flexcomp,
    compile_flexcomp_shell,
    flexcomp_pinned,
    flexcomp_node_name,
    flexcomp_vertex_name,
)
from ..gpu.constants import (
    MODEL_JOINT_SIZE,
    JOINT_IDX_TYPE,
    JOINT_IDX_BODY_ID,
    JOINT_IDX_QPOS_ADR,
    JOINT_IDX_DOF_ADR,
    JOINT_IDX_AXIS_X,
    JOINT_IDX_AXIS_Y,
    JOINT_IDX_AXIS_Z,
)
from .interp import FlexInterp
from .passive import FlexNodes
from .shell import FlexShell
from .world import FlexBody, FlexWorld, ShellBody
from ..gpu.constants import MODEL_META_IDX_TIMESTEP


def _slide_body[
    DTYPE: DType, D: DimsLike
](name: String, fmd: FlatModelDef, m: Model[DTYPE, D], njoint: Int) raises -> Array[Int, 3]:
    """The body named `name`, on three slides along x, y, z in that order:
    its index, its first slide's `qpos` and `qvel` addresses."""
    var b = -1
    for j in range(len(fmd.body_names)):
        if fmd.body_names[j] == name:
            b = j
            break
    if b < 0:
        raise Error(
            String("add_flexes: no body named ") + name
            + " (was the model loaded from the same text?)"
        )
    var first = -1
    var count = 0
    for j in range(njoint):
        var jo = j * MODEL_JOINT_SIZE
        if Int(Float64(m.joints.data[jo + JOINT_IDX_BODY_ID])) == b:
            var ok = Int(Float64(m.joints.data[jo + JOINT_IDX_TYPE])) == JNT_SLIDE
            var ax = Float64(m.joints.data[jo + JOINT_IDX_AXIS_X + count])
            if not ok or count > 2 or ax != 1.0:
                raise Error(
                    String("add_flexes: body ") + name
                    + " is not on three slides along x, y, z"
                )
            if count == 0:
                first = j
            count += 1
    if count != 3:
        raise Error(String("add_flexes: body ") + name + " does not have three joints")
    var fo = first * MODEL_JOINT_SIZE
    var out = Array[Int, 3](fill=0)
    out[0] = b
    out[1] = Int(Float64(m.joints.data[fo + JOINT_IDX_QPOS_ADR]))
    out[2] = Int(Float64(m.joints.data[fo + JOINT_IDX_DOF_ADR]))
    return out^


def add_flexes[
    DTYPE: DType, D: DimsLike
](
    mut world: FlexWorld[DTYPE],
    specs: List[FlexcompSpec],
    fmd: FlatModelDef,
    m: Model[DTYPE, D],
    dims: D,
) raises:
    """Add to `world` the flex of every spec, on the node bodies the loader
    generated for it."""
    comptime S = Scalar[DTYPE]
    var njoint = dims.get_njoint()
    # `<flag island="disable">` is the model's; every spec carries it
    for k in range(len(specs)):
        if not specs[k].island:
            world.island_solve = False
    for k in range(len(specs)):
        var friction = List[S]()
        var solref = List[S]()
        var solimp = List[S]()
        for i in range(3):
            friction.append(S(specs[k].friction[i]))
        for i in range(2):
            solref.append(S(specs[k].solref[i]))
        for i in range(5):
            solimp.append(S(specs[k].solimp[i]))
        if specs[k].dim == 2:
            # a shell: a body per vertex, `name_i`
            var sg = compile_flexcomp_shell[DTYPE](specs[k])
            var sq = List[Int](capacity=sg.nvert)
            var sd = List[Int](capacity=sg.nvert)
            var sb = List[Int](capacity=sg.nvert)
            for i in range(sg.nvert):
                if flexcomp_pinned(specs[k], i):
                    # pinned: no body, no dof, on the world where the grid
                    # puts it (MuJoCo's `flex_vert`, `flex_vertbodyid` 0)
                    sb.append(0)
                    sq.append(-1)
                    sd.append(-1)
                    continue
                var a = _slide_body[DTYPE, D](flexcomp_vertex_name(specs[k], i), fmd, m, njoint)
                sb.append(a[0])
                sq.append(a[1])
                sd.append(a[2])
            var shell = FlexShell[DTYPE](
                sg.nvert, sg.elem.copy(), sg.elemedge.copy(), sg.edge.copy(), sg.flap.copy(),
                sg.membrane(), sg.bending.copy(), sg.length0.copy(), S(specs[k].damping),
            )
            var body_s = ShellBody[DTYPE](
                shell^, sg.vert.copy(), sq^, sd^, S(Float64(m.meta.data[MODEL_META_IDX_TIMESTEP])),
            )
            body_s.set_contact(
                sb^, S(specs[k].radius), S(specs[k].margin), S(specs[k].gap), specs[k].condim,
                specs[k].priority, specs[k].contype, specs[k].conaffinity, friction^, solref^, solimp^,
            )
            body_s.selfcollide = specs[k].selfcollide
            body_s.midphase = specs[k].midphase
            world.add_shell(body_s^)
            continue
        var g = compile_flexcomp[DTYPE](specs[k])
        var nn = len(g.node_mass)
        var qadr = List[Int](capacity=nn)
        var dofadr = List[Int](capacity=nn)
        var node_body = List[Int](capacity=nn)
        for i in range(nn):
            var a = _slide_body[DTYPE, D](flexcomp_node_name(specs[k], i), fmd, m, njoint)
            node_body.append(a[0])
            qadr.append(a[1])
            dofadr.append(a[2])
        var body = FlexBody[DTYPE](
            FlexNodes[DTYPE](
                FlexInterp[DTYPE](
                    g.order, g.cx, g.cy, g.cz, S(specs[k].damping),
                    g.node.copy(), g.stiffness.copy(),
                ),
                qadr^,
                dofadr^,
            ),
            node_body^,
            g.vert0.copy(),
            g.vertcell.copy(),
            g.elem.copy(),
            g.elemlayer.copy(),
            specs[k].activelayers,
            S(specs[k].radius),
            S(specs[k].margin),
            S(specs[k].gap),
            specs[k].condim,
            specs[k].priority,
            specs[k].contype,
            specs[k].conaffinity,
            friction^,
            solref^,
            solimp^,
        )
        world.add(body^)
