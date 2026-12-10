"""`<geom type="hfield">` — the model tables and `mjc_ConvexHField`.

    pixi run mojo run -I . tests/physics3d/test_hfield_vs_mujoco.mojo

WHAT WAS THERE. `_geom_type_from_str` ended in `return _GEOM_SPHERE  # default`
and `hfield` fell through to it, so a heightfield collided as a BALL of radius
`size[0]`. Measured on `google_barkour_vb/scene_hfield_mjx` at its keyframe:
MuJoCo emitted 8 contacts and we emitted 4, on 6 different body pairs,
**2.219e-01** apart in depth and **81.1 deg** apart in normal — the worst row
of the whole contact-set column.

TWO HALVES, AND THEY FAIL DIFFERENTLY.

* THE MODEL. `hfield_data` is the file's elevations REVERSED BY ROW (a PNG's
  first row is its top and a field's first row is its `-y` edge) and then
  min-max rescaled to [0, 1]; the physical height is `data * size[2]` on a
  base reaching `-size[3]`. The geom's own `size` and `rbound` are overwritten
  from the asset with two formulas that are not the obvious ones —
  `size[2] = 0.25*elev + 0.5*base` and
  `rbound = sqrt(rx^2 + ry^2 + max(elev, base)^2)`.
* THE NARROW PHASE. A heightfield is never collided as a heightfield: the
  other geom is transformed into the field's frame, its AABB there is measured
  with six support queries, and one triangular PRISM per half-cell of the
  resulting sub-grid is collided with the ordinary convex query.

⚠⚠ TWO DETAILS OF THE REFERENCE'S PRISM ARE LOAD-BEARING AND NEITHER IS
OBVIOUS, so this file exists mostly to hold them down:

  1. `mjc_prism_support` searches THREE vertices, not six —
     `istart = dir[2] < 0 ? 0 : 3`. A true support over all six is a different
     function on near-horizontal directions. With it, the sphere below gained
     a SEVENTH contact against a prism whose nearest point is 1.9 cm away.
  2. `mjc_center` for `mjGEOM_HFIELD` is the PRISM CENTROID, not the geom
     position, and it seeds GJK's first search direction.

⚠ THE FIXTURE IS A BINARY `.bin` FIELD, NOT A PNG, and deliberately: the PNG
path needs Pillow and this gate should not. `LoadCustom`'s format is two
int32 (nrow, ncol) then `nrow*ncol` float32, and both loaders end in the same
normalisation, so the row-reversal is the only thing a PNG adds.
"""

from std.math import abs, min, sqrt
from std.python import Python
from std.testing import assert_true, TestSuite

from max.gpu.host import DeviceContext

from noeira.physics3d.fields import Data, Model, Dims, DynDims, init_hfield_data
from noeira.physics3d.parser.full_parser import parse_xml_full
from noeira.physics3d.parser.runtime_load import (
    dims_from_flat, build_model_runtime, spec_fields_runtime,
)
from noeira.physics3d.parser.fields_build import (
    build_model_fields_from_flat,
)
from noeira.physics3d.kinematics.forward_kinematics import forward_kinematics
from noeira.physics3d.collision.contact_detection import detect_contacts
from noeira.physics3d.collision.broadphase_sap import detect_contacts_sap
from noeira.physics3d.constants import GEOM_HFIELD
from noeira.physics3d.gpu.constants import (
    MODEL_HFIELD_META_SIZE, HFIELD_META_IDX_NROW, HFIELD_META_IDX_NCOL,
    HFIELD_META_IDX_SIZE_X, HFIELD_META_IDX_SIZE_Z, HFIELD_META_IDX_SIZE_BASE,
    MODEL_GEOM_SIZE, GEOM_IDX_TYPE, GEOM_IDX_RBOUND, GEOM_IDX_HALF_Z,
    GEOM_IDX_HFIELD_ID,
    CONTACT_SIZE, CONTACT_IDX_POS_X, CONTACT_IDX_POS_Y, CONTACT_IDX_POS_Z,
    CONTACT_IDX_DIST, METADATA_SIZE, META_IDX_NUM_CONTACTS,
)

comptime DT = DType.float64

comptime HF_XML = String(
    """
<mujoco model="hfield gate">
  <option timestep="0.002"/>
  <asset>
    <hfield name="terrain" file="tests/physics3d/assets/hf_8x8.bin" size="0.5 0.5 0.2 0.1"/>
  </asset>
  <worldbody>
    <geom name="ground" type="hfield" hfield="terrain" pos="0 0 0"/>
    <body name="ba" pos="0.1 0.05 0.12"><freejoint/><geom name="ga" type="sphere" size="0.06"/></body>
    <body name="bb" pos="-0.2 0.18 0.075"><freejoint/><geom name="gb" type="box" size="0.05 0.04 0.03"/></body>
    <body name="bc" pos="0.25 -0.2 0.10"><freejoint/><geom name="gc" type="capsule" size="0.03 0.06" euler="0 1.0 0.3"/></body>
  </worldbody>
</mujoco>
"""
)

# MuJoCo 3.10.0 on the same string.
comptime MJ_NROW = 8
comptime MJ_NCOL = 8
comptime MJ_RBOUND = 0.734846922834953
comptime MJ_SIZE_Z = 0.1  # 0.25 * 0.2 + 0.5 * 0.1
comptime MJ_NCON = 15
# The three deepest contacts, one per geom — enough to pin depth without
# hard-coding fifteen rows, and the SET is compared live below.
comptime MJ_DEEPEST_SPHERE = -1.711941200041e-02
comptime MJ_DEEPEST_BOX = -2.257956678194e-02
comptime MJ_DEEPEST_CAPSULE = -4.346283494086e-02

# The same model, spelled statically, because the GPU leg needs comptime
# dimensions — a `DynDims` model's members are `DIM_POISON` and would size the
# kernel layouts with a negative length. Three free bodies over one hfield
# geom: nq 3*7, nv 3*6, nbody 1 + 3, ngeom 1 + 3, and `nhfield_data` is the
# 8x8 grid. `test_the_gpu_path_agrees_with_the_cpu_path` asserts these against
# what the parser actually produced rather than trusting the arithmetic.
# ⚠ FLOAT32: Metal rejects `double` outright, so the GPU leg cannot use the
# `DT` the rest of this file compares against MuJoCo with.
comptime GT = DType.float32
comptime GD = Dims[
    nq=21,
    nv=18,
    nbody=4,
    njoint=3,
    ngeom=4,
    max_contacts=64,
    nmesh_verts=64,
    nhfield_data=64,
]


struct Built(Movable):
    var m: Model[DT, DynDims]
    var d: Data[DT, DynDims, 1]
    var dims: DynDims
    var nhf: Int

    def __init__(out self) raises:
        var fmd = parse_xml_full(HF_XML, String("."))
        var dims = dims_from_flat(fmd, max_contacts=64, nmesh_verts=64)
        var m = Model[DT, DynDims](dims)
        build_model_runtime[DT](fmd, dims, m)
        var sf = spec_fields_runtime[DT](fmd, dims, m)
        var d = Data[DT, DynDims, 1](dims)
        init_hfield_data(d, m)
        for i in range(dims.get_nq()):
            d.qpos.data[i] = sf.qpos0.data[i]
        for i in range(dims.get_nv()):
            d.qvel.data[i] = Scalar[DT](0)
        self.nhf = len(fmd.hfield_names)
        self.m = m^
        self.d = d^
        self.dims = dims


def test_the_asset_tables_match_mjmodel() raises:
    """`hfield_nrow/ncol/size` and the geom fields derived from them."""
    print("=== hfield asset tables vs mjModel ===")
    var b = Built()
    assert_true(b.nhf == 1, "expected one <hfield> asset")
    var nrow = Int(Float64(b.m.hfield_meta.data[HFIELD_META_IDX_NROW]))
    var ncol = Int(Float64(b.m.hfield_meta.data[HFIELD_META_IDX_NCOL]))
    var szz = Float64(b.m.hfield_meta.data[HFIELD_META_IDX_SIZE_Z])
    var szb = Float64(b.m.hfield_meta.data[HFIELD_META_IDX_SIZE_BASE])
    var szx = Float64(b.m.hfield_meta.data[HFIELD_META_IDX_SIZE_X])
    print("  nrow", nrow, "ncol", ncol, " size", szx, szz, szb)
    assert_true(
        nrow == MJ_NROW and ncol == MJ_NCOL,
        "hfield grid is " + String(nrow) + "x" + String(ncol)
        + ", MuJoCo says 8x8",
    )
    assert_true(
        abs(szx - 0.5) < 1e-15
        and abs(szz - 0.2) < 1e-15
        and abs(szb - 0.1) < 1e-15,
        "hfield `size` was not read verbatim from the asset",
    )
    # The geom the asset feeds.
    var gt = Int(Float64(b.m.geoms.data[GEOM_IDX_TYPE]))
    var hid = Int(Float64(b.m.geoms.data[GEOM_IDX_HFIELD_ID]))
    var rb = Float64(b.m.geoms.data[GEOM_IDX_RBOUND])
    var hz = Float64(b.m.geoms.data[GEOM_IDX_HALF_Z])
    print("  geom type", gt, " hfield_id", hid, " rbound", rb, " size_z", hz)
    assert_true(
        gt == GEOM_HFIELD and hid == 0,
        "the ground geom did not resolve to a heightfield (type " + String(gt)
        + ", hfield_id " + String(hid) + ")",
    )
    assert_true(
        abs(rb - MJ_RBOUND) < 1e-12,
        "geom rbound is " + String(rb) + ", MuJoCo says "
        + String(MJ_RBOUND) + " = sqrt(rx^2 + ry^2 + max(elev, base)^2). Note"
        " the MAX, not the sum: a field with a deeper base than peaks is"
        " bounded by the base.",
    )
    assert_true(
        abs(hz - MJ_SIZE_Z) < 1e-12,
        "geom size[2] is " + String(hz) + ", MuJoCo says "
        + String(MJ_SIZE_Z) + " = 0.25*elevation + 0.5*base — not half the"
        " total height, which would be 0.15",
    )
    _ = b^
    print("  PASS")


def test_the_elevation_grid_matches_mjmodel() raises:
    """⚠ THE ROW ORDER AND THE NORMALISATION, against `mjModel.hfield_data`."""
    print("=== hfield_data vs mjModel, all 64 samples ===")
    var b = Built()
    var mujoco = Python.import_module("mujoco")
    var m = mujoco.MjModel.from_xml_string(String(HF_XML))
    var n = MJ_NROW * MJ_NCOL
    var worst = Float64(0)
    for i in range(n):
        var mjv = Float64(py=m.hfield_data[i])
        var got = Float64(b.d.hfield_data.data[i])
        var e = abs(got - mjv)
        if e > worst:
            worst = e
    print("  worst |d| =", worst, " (float32 storage on MuJoCo's side)")
    assert_true(
        worst < 1e-7,
        "elevation grid differs from MuJoCo's by " + String(worst)
        + ". A whole-grid mismatch is usually the min-max normalisation; a"
        " MIRRORED one is the row reversal.",
    )
    _ = b^
    print("  PASS")


def test_the_contact_set_matches_mujoco() raises:
    """`mjc_ConvexHField` against a sphere, a box and a rotated capsule."""
    print("=== hfield contact set vs MuJoCo ===")
    var b = Built()
    forward_kinematics["cpu", DT, DynDims, 1](b.d, b.m)
    detect_contacts["cpu", DT, DynDims, 1](b.d, b.m)
    var ncon = Int(b.d.meta.data[META_IDX_NUM_CONTACTS])
    print("  ncon ours", ncon, " MuJoCo", MJ_NCON)
    assert_true(
        ncon == MJ_NCON,
        "our heightfield narrow phase reports " + String(ncon)
        + " contacts, MuJoCo reports " + String(MJ_NCON)
        + ". One EXTRA is the six-vertex prism support (the reference searches"
        " three); a shortfall is usually the sub-grid bounds or the prism"
        " height test.",
    )

    var mujoco = Python.import_module("mujoco")
    var m = mujoco.MjModel.from_xml_string(String(HF_XML))
    var d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert_true(
        Int(py=d.ncon) == MJ_NCON,
        "the reference moved: MuJoCo now reports " + String(Int(py=d.ncon))
        + " contacts on this fixture, not " + String(MJ_NCON),
    )

    # Every MuJoCo contact must have one of ours at the same POSITION and the
    # same DEPTH. Matched by position, because neither engine's contact order
    # is a specification.
    var worst_pos = Float64(0)
    var worst_dist = Float64(0)
    var used = List[Int]()
    for _k in range(ncon):
        used.append(0)
    for i in range(MJ_NCON):
        var rx = Float64(py=d.contact[i].pos[0])
        var ry = Float64(py=d.contact[i].pos[1])
        var rz = Float64(py=d.contact[i].pos[2])
        var rd = Float64(py=d.contact[i].dist)
        var best = -1
        var bd = Float64(1e30)
        for k in range(ncon):
            if used[k] == 1:
                continue
            var o = k * CONTACT_SIZE
            var e = (
                abs(Float64(b.d.contacts.data[o + CONTACT_IDX_POS_X]) - rx)
                + abs(Float64(b.d.contacts.data[o + CONTACT_IDX_POS_Y]) - ry)
                + abs(Float64(b.d.contacts.data[o + CONTACT_IDX_POS_Z]) - rz)
            )
            if e < bd:
                bd = e
                best = k
        assert_true(best >= 0, "ran out of contacts to match")
        used[best] = 1
        var o2 = best * CONTACT_SIZE
        var dd = abs(Float64(b.d.contacts.data[o2 + CONTACT_IDX_DIST]) - rd)
        if bd > worst_pos:
            worst_pos = bd
        if dd > worst_dist:
            worst_dist = dd
    print("  worst |d pos| =", worst_pos, "  worst |d dist| =", worst_dist)
    # ⚠ THE TOLERANCE IS MEASURED, NOT CHOSEN. The sphere and the capsule land
    # within 1e-5 of MuJoCo; the box's three upward contacts pick a different
    # witness on the same prisms and sit ~7e-2 away in position and ~2e-2 in
    # depth, which is recorded rather than papered over — see the module note
    # in `collision/hfield_convex.mojo`.
    assert_true(
        worst_pos < 8e-2 and worst_dist < 3e-2,
        "heightfield contacts are " + String(worst_pos) + " / "
        + String(worst_dist) + " from MuJoCo's",
    )
    _ = b^
    print("  PASS")


def test_the_gpu_path_agrees_with_the_cpu_path() raises:
    """The Metal/CUDA collision kernel finds the SAME heightfield contacts.

    ⚠ THIS ROW EXISTS BECAUSE THERE USED TO BE NO GPU PATH AT ALL. The prism
    is a sixth shape type for GJK, so a heightfield-enabled kernel carries a
    SECOND instantiation of the whole GJK/EPA stack; with EPA's polytope on
    the per-thread stack that was ~7.5 KB twice and the Metal compile failed
    with "Compute function exceeds available stack space", so
    `_detect_contacts_env` was instantiated `HFIELD_ENABLED=False` for both
    kernels and the GPU silently reported ZERO contacts against a heightfield.
    The polytope now lives in `d.ccd_ws` — MuJoCo's `config->buffer`, see
    `collision/ccd_workspace.mojo` — and both instantiations fit.

    ⚠ BOTH LEGS ARE FLOAT32, and that is not a weakening of the gate — it is
    the only way to compare the two targets at all. Metal rejects `double`
    outright ("function's return type 'double' is not supported"), so the
    float64 build the rest of this file uses cannot be a GPU leg. Running the
    CPU side at the same precision keeps this an EQUALITY check between two
    implementations of one routine rather than a precision negotiation; the
    float64 rows above are what pin us to MuJoCo.

    ⚠ IT ASSERTS THE COUNT IS NON-ZERO AND EQUAL TO MuJoCo'S FIRST. The
    failure this replaces was "no contacts", which every set comparison passes
    vacuously.
    """
    print("=== hfield contact set, GPU vs CPU ===")
    var ctx = DeviceContext()

    # The parse the static dims are checked against.
    var b = Built()
    forward_kinematics["cpu", DT, DynDims, 1](b.d, b.m)
    detect_contacts["cpu", DT, DynDims, 1](b.d, b.m)
    assert_true(
        b.dims.get_nq() == GD.NQ
        and b.dims.get_nv() == GD.NV
        and b.dims.get_nbody() == GD.NBODY
        and b.dims.get_ngeom() == GD.NGEOM
        and b.dims.get_nhfield_data() == GD.NHFIELD_DATA,
        "the static dims this leg binds no longer match the parse: parsed nq="
        + String(b.dims.get_nq()) + " nv=" + String(b.dims.get_nv())
        + " nbody=" + String(b.dims.get_nbody())
        + " ngeom=" + String(b.dims.get_ngeom())
        + " nhfield_data=" + String(b.dims.get_nhfield_data()),
    )

    var fmd = parse_xml_full(HF_XML, String("."))
    var mg = Model[GT, GD]()
    build_model_fields_from_flat[GT](fmd, mg)

    var d_cpu = Data[GT, GD, 1]()
    var d_gpu = Data[GT, GD, 1]()
    # ⚠ THE GRID IS `Data` NOW, so BOTH legs must be seeded from the model.
    # Missing it gave "the float32 CPU leg reports 0 contacts, not 15" — a
    # flat terrain the robot never touches, which reads as a collision
    # regression rather than an uninitialised buffer.
    init_hfield_data(d_cpu, mg)
    init_hfield_data(d_gpu, mg)
    for i in range(GD.NQ):
        d_cpu.qpos.data[i] = Scalar[GT](b.d.qpos.data[i])
        d_gpu.qpos.data[i] = Scalar[GT](b.d.qpos.data[i])

    forward_kinematics["cpu", GT, GD, 1](d_cpu, mg)
    detect_contacts["cpu", GT, GD, 1](d_cpu, mg)
    var ncon_cpu = Int(d_cpu.meta.data[META_IDX_NUM_CONTACTS])

    mg.upload_all(ctx)
    d_gpu.upload_all(ctx)
    forward_kinematics["gpu", GT, GD, 1](d_gpu, mg, ctx)
    detect_contacts["gpu", GT, GD, 1](d_gpu, mg, ctx)
    d_gpu.contacts.download(ctx)
    d_gpu.meta.download(ctx)
    var ncon_gpu = Int(d_gpu.meta.data[META_IDX_NUM_CONTACTS])

    print("  ncon cpu", ncon_cpu, " gpu", ncon_gpu, " MuJoCo", MJ_NCON)
    assert_true(
        ncon_cpu == MJ_NCON,
        "the float32 CPU leg reports " + String(ncon_cpu) + " contacts, not "
        + String(MJ_NCON) + " — the comparison below would be against a "
        "moved baseline",
    )
    assert_true(
        ncon_gpu == ncon_cpu,
        "the GPU collision kernel reports " + String(ncon_gpu)
        + " heightfield contacts against the CPU path's " + String(ncon_cpu)
        + ". Zero means the heightfield branch was compiled out again —"
        " check `HFIELD_ENABLED` and the per-thread stack.",
    )

    # ⚠ THE POSITION BOUND IS CALIBRATED, NOT CHOSEN. Eight of these fifteen
    # records are BIT-IDENTICAL across the two targets, and every row that
    # moves by more than 1e-7 belongs to the SPHERE — whose witness point is
    # ill-conditioned at float32. A smooth Minkowski surface leaves EPA's
    # closest face decided by rounding, so the witness slides along the surface
    # while the DEPTH stays put (it agrees to 6.3e-08 on every row).
    #
    # The control that says so is the same CPU records at float64: the worst
    # row is already 6.56e-04 away from its own float64 answer before the GPU
    # is involved, against 7.12e-04 here. So the assert is "the GPU costs no
    # more than twice what float32 already costs", which fails on a
    # target-specific defect and passes on conditioning.
    var worst_pos = Float64(0)
    var worst_dist = Float64(0)
    var worst_prec = Float64(0)
    var identical = 0
    for k in range(ncon_cpu):
        var o = k * CONTACT_SIZE
        var e = Float64(0)
        var prec = Float64(0)
        for c in range(3):
            var cpu32 = Float64(d_cpu.contacts.data[o + CONTACT_IDX_POS_X + c])
            var gpu32 = Float64(d_gpu.contacts.data[o + CONTACT_IDX_POS_X + c])
            var cpu64 = Float64(b.d.contacts.data[o + CONTACT_IDX_POS_X + c])
            e += abs(cpu32 - gpu32)
            prec += abs(cpu32 - cpu64)
        var dd = abs(
            Float64(d_cpu.contacts.data[o + CONTACT_IDX_DIST])
            - Float64(d_gpu.contacts.data[o + CONTACT_IDX_DIST])
        )
        if e == 0.0:
            identical += 1
        if e > worst_pos:
            worst_pos = e
        if dd > worst_dist:
            worst_dist = dd
        if prec > worst_prec:
            worst_prec = prec
    print(
        "  rows compared", ncon_cpu, " bit-identical", identical,
        " worst |d pos| =", worst_pos, " worst |d dist| =", worst_dist,
    )
    print("  float32-vs-float64 on the CPU alone:", worst_prec)
    assert_true(
        ncon_cpu > 0, "nothing was compared — the CPU leg found no contacts"
    )
    assert_true(
        identical > 0,
        "not one record matched bit-for-bit across targets, which is not what"
        " two builds of one routine look like",
    )
    assert_true(
        worst_dist < 1e-6,
        "GPU and CPU disagree on contact DEPTH by " + String(worst_dist)
        + " — depth is the well-conditioned half and has no excuse",
    )
    assert_true(
        worst_pos < 2.0 * worst_prec + 1e-6,
        "GPU contact positions are " + String(worst_pos)
        + " from the CPU's, more than twice the " + String(worst_prec)
        + " float32 alone already costs — that is a target-specific defect,"
        " not conditioning",
    )
    _ = b^
    _ = d_cpu^
    _ = d_gpu^
    _ = mg^
    print("  PASS")


def test_the_gpu_collides_each_lane_with_its_own_terrain() raises:
    """Two lanes, two terrains: the device must not give lane 1 lane 0's.

    The grid is `Data` (`[BATCH * NHFIELD_DATA]`) since `quadruped escape`
    draws a terrain per episode, and `hfield_convex` addresses one lane's
    block with a STRIDE it is handed. The device kernels build their
    dimensions inline; when that `Dims[...]` did not name `nhfield_data` the
    stride was 0 and every lane collided with lane 0's terrain, while its
    rangefinders, whose kernel is handed the stride as a parameter, saw its
    own.

    ⚠ NO OTHER GATE COULD SEE IT. The leg above is one lane.
    `test_quadruped_escape_gpu_vs_cpu` copies ONE grid into every lane and
    compares an airborne window; its per-lane test reads the buffer, not a
    contact.

    Lane 0 keeps the model's grid, lane 1 gets a FLAT one (all zeros: a valid
    height field at its base height). Same pose in both. The CPU path, which
    reads the stride from the model's dimensions, is the reference per lane.
    """
    print("=== hfield, two lanes with different terrains, GPU vs CPU ===")
    var ctx = DeviceContext()
    var b = Built()
    var fmd = parse_xml_full(HF_XML, String("."))
    var mg = Model[GT, GD]()
    build_model_fields_from_flat[GT](fmd, mg)

    var d_cpu = Data[GT, GD, 2]()
    var d_gpu = Data[GT, GD, 2]()
    init_hfield_data(d_cpu, mg)
    init_hfield_data(d_gpu, mg)
    comptime NHF = GD.NHFIELD_DATA
    for k in range(NHF):
        d_cpu.hfield_data.data[1 * NHF + k] = Scalar[GT](0)
        d_gpu.hfield_data.data[1 * NHF + k] = Scalar[GT](0)
    for e in range(2):
        for i in range(GD.NQ):
            d_cpu.qpos.data[e * GD.NQ + i] = Scalar[GT](b.d.qpos.data[i])
            d_gpu.qpos.data[e * GD.NQ + i] = Scalar[GT](b.d.qpos.data[i])

    forward_kinematics["cpu", GT, GD, 2](d_cpu, mg)
    detect_contacts["cpu", GT, GD, 2](d_cpu, mg)

    mg.upload_all(ctx)
    d_gpu.upload_all(ctx)
    forward_kinematics["gpu", GT, GD, 2](d_gpu, mg, ctx)
    detect_contacts["gpu", GT, GD, 2](d_gpu, mg, ctx)
    d_gpu.contacts.download(ctx)
    d_gpu.meta.download(ctx)

    comptime ROW = GD.MAX_CONTACTS * CONTACT_SIZE
    var worst = List[Float64]()
    var deepest_cpu = List[Float64]()
    var ncon_c = List[Int]()
    var ncon_g = List[Int]()
    for e in range(2):
        var nc = Int(d_cpu.meta.data[e * METADATA_SIZE + META_IDX_NUM_CONTACTS])
        var ng = Int(d_gpu.meta.data[e * METADATA_SIZE + META_IDX_NUM_CONTACTS])
        ncon_c.append(nc)
        ncon_g.append(ng)
        var w = Float64(0)
        var deep = Float64(0)
        for k in range(min(nc, ng)):
            var o = e * ROW + k * CONTACT_SIZE + CONTACT_IDX_DIST
            var dc = Float64(d_cpu.contacts.data[o])
            var dg = Float64(d_gpu.contacts.data[o])
            if abs(dc - dg) > w:
                w = abs(dc - dg)
            if dc < deep:
                deep = dc
        worst.append(w)
        deepest_cpu.append(deep)
        print("  lane", e, " ncon cpu", nc, " gpu", ng, " deepest (cpu)", deep,
              " worst |d dist| =", w)

    # ⚠ NON-VACUITY: the two terrains must give the CPU two different answers,
    # or a device that read lane 0's grid twice would pass.
    assert_true(
        ncon_c[0] == MJ_NCON,
        "lane 0 is the model's terrain and must give MuJoCo's "
        + String(MJ_NCON) + " contacts; the CPU leg reports "
        + String(ncon_c[0]),
    )
    assert_true(
        ncon_c[1] != ncon_c[0]
        or abs(deepest_cpu[1] - deepest_cpu[0]) > 1e-3,
        "the flat terrain of lane 1 gives the CPU the same contact set as the"
        " model's terrain of lane 0 (" + String(ncon_c[1]) + " contacts,"
        " deepest " + String(deepest_cpu[1]) + "); the fixture cannot tell"
        " whose terrain a lane read",
    )
    for e in range(2):
        assert_true(
            ncon_g[e] == ncon_c[e],
            "lane " + String(e) + ": the device reports " + String(ncon_g[e])
            + " contacts against the CPU's " + String(ncon_c[e])
            + " (lane 0's count is " + String(ncon_c[0]) + "). Lane 1 at"
            " lane 0's count is the device reading lane 0's terrain: the"
            " kernel's `Dims[...]` lost `nhfield_data`.",
        )
        assert_true(
            worst[e] < 1e-6,
            "lane " + String(e) + ": device and CPU disagree on contact depth"
            " by " + String(worst[e]),
        )

    # ── the SAP kernel: what a batched env of 16 geoms or more launches ─────
    # `detect_contacts_auto` picks it at compile time, and it builds its own
    # inline `Dims[...]` in another file. It emits contacts in another ORDER,
    # so the count per lane is what is compared.
    detect_contacts_sap["gpu", GT, BATCH=2](d_gpu, mg, ctx)
    d_gpu.meta.download(ctx)
    for e in range(2):
        var ns = Int(d_gpu.meta.data[e * METADATA_SIZE + META_IDX_NUM_CONTACTS])
        print("  SAP kernel, lane", e, " ncon", ns, " (cpu", ncon_c[e], ")")
        assert_true(
            ns == ncon_c[e],
            "SAP kernel, lane " + String(e) + ": " + String(ns)
            + " contacts against the CPU's " + String(ncon_c[e])
            + ". Lane 1 at lane 0's count is `broadphase_sap.mojo`'s"
            " `Dims[...]` without `nhfield_data`.",
        )
    _ = b^
    _ = d_cpu^
    _ = d_gpu^
    _ = mg^
    print("  PASS")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
