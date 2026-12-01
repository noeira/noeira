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
    flexcomp_node_name,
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
from .world import FlexBody, FlexWorld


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
    for k in range(len(specs)):
        var g = compile_flexcomp[DTYPE](specs[k])
        var nn = len(g.node_mass)
        var qadr = List[Int](capacity=nn)
        var dofadr = List[Int](capacity=nn)
        var node_body = List[Int](capacity=nn)
        for i in range(nn):
            var name = flexcomp_node_name(specs[k], i)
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
            # the body's joints: three slides along x, y, z, in that order
            var first = -1
            var count = 0
            for j in range(njoint):
                var jo = j * MODEL_JOINT_SIZE
                if Int(Float64(m.joints.data[jo + JOINT_IDX_BODY_ID])) == b:
                    var ok = Int(Float64(m.joints.data[jo + JOINT_IDX_TYPE])) == JNT_SLIDE
                    var ax = Float64(m.joints.data[jo + JOINT_IDX_AXIS_X + count])
                    if not ok or count > 2 or ax != 1.0:
                        raise Error(
                            String("add_flexes: node body ") + name
                            + " is not on three slides along x, y, z"
                        )
                    if count == 0:
                        first = j
                    count += 1
            if count != 3:
                raise Error(
                    String("add_flexes: node body ") + name
                    + " does not have three joints"
                )
            var fo = first * MODEL_JOINT_SIZE
            qadr.append(Int(Float64(m.joints.data[fo + JOINT_IDX_QPOS_ADR])))
            dofadr.append(Int(Float64(m.joints.data[fo + JOINT_IDX_DOF_ADR])))
            node_body.append(b)
        var friction = List[S]()
        var solref = List[S]()
        var solimp = List[S]()
        for i in range(3):
            friction.append(S(specs[k].friction[i]))
        for i in range(2):
            solref.append(S(specs[k].solref[i]))
        for i in range(5):
            solimp.append(S(specs[k].solimp[i]))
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
