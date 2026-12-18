"""_mt parity gate: cooperative within-env (PARALLEL=True) fields kernels
vs the serial fields kernels — same inputs, GPU vs GPU, BIT-EXACT.

A. Walker2D (NQ=9, NBODY=8), BATCH=2: per-op chained parity for every
   ported op — FK -> body velocities -> subtree_com (serial, shared) ->
   cdof -> CRBA -> LDL factor -> M^-1 -> RNE. Each side runs its own chain
   (serial vs PARALLEL dispatchers); every output tensor compared bit-exact
   after each op.
B. Humanoid (NBODY=14, real multi-level tree): FK + body-velocity parity
   (the level-parallel schedules with actual depth).
C. Integrator-level: RK4Integrator[..., PARALLEL_GPU=True] vs
   [..., PARALLEL_GPU=False] on Walker2D WITH CONTACTS, 3 full steps,
   qpos/qvel/qacc + contact records; contacts asserted > 0. Bit-exact,
   except on NVIDIA: PARALLEL_GPU=True runs the one-warp dynamics there
   (`je_budget.warp_smooth_route`), whose sums are in another order, and
   the two agree to `WARP_BAR`.

Run: pixi run -e apple mojo run -I . tests/physics3d/test_fields_mt_parity.mojo
"""

from std.math import abs
from max.gpu.host import default_accelerator
from max.gpu.host import DeviceContext

from noeira.nn.core.tensor import TensorImpl
from noeira.physics3d.fields import Data, Model, DynamicsScratch, Dims, DimsLike
from noeira.physics3d.kinematics.forward_kinematics import (
    forward_kinematics,
    compute_body_velocities,
)
from noeira.physics3d.dynamics.subtree_com import (
    compute_subtree_com,
)
from noeira.physics3d.dynamics.cdof import compute_cdof
from noeira.physics3d.dynamics.mass_matrix import (
    compute_mass_matrix,
)
from noeira.physics3d.dynamics.ldl import (
    ldl_factor,
    ldl_solve,
    compute_m_inv,
)
from noeira.physics3d.dynamics.rne import (
    compute_bias_forces_rne,
)
from noeira.physics3d.integrator.rk4 import RK4Integrator
from noeira.physics3d.gpu.constants import (
    META_IDX_NUM_CONTACTS,
    CONTACT_SIZE,
    METADATA_SIZE,
)
from noeira.envs.walker2d.walker2d_xml import Walker2dModel
from noeira.envs.humanoid.humanoid_xml import HumanoidModel
from noeira.physics3d.parser import ModelDefFromXML
from noeira.physics3d.parser.xml_parser import parse_xml
from noeira.physics3d.types import ConeType
from noeira.physics3d.model.model_dims import ModelDims

comptime DTYPE = DType.float32

# ── Walker2D dims ──────────────────────────────────────────────────────────
comptime NQ = Walker2dModel.NQ  # 9
comptime NV = Walker2dModel.NV  # 9
comptime NBODY = Walker2dModel.NBODY  # 8
comptime NJOINT = Walker2dModel.NJOINT  # 9
comptime NGEOM = Walker2dModel.NGEOM  # 8
comptime MC = Walker2dModel.MAX_CONTACTS  # 20
comptime NEQ = Walker2dModel.MAX_EQUALITY
comptime NTD = Walker2dModel.MAX_TENDON
comptime NSITE = Walker2dModel.NSITE
comptime NEXCL = Walker2dModel.NEXCLUDE
comptime MD = ModelDims[Walker2dModel]
comptime CONE = Walker2dModel.CONE_TYPE
comptime BATCH = 2

# ── Humanoid dims (deep tree: NBODY=14) ────────────────────────────────────
comptime H_NQ = HumanoidModel.NQ  # 24
comptime H_NV = HumanoidModel.NV  # 23
comptime H_NBODY = HumanoidModel.NBODY  # 14
comptime H_NJOINT = HumanoidModel.NJOINT  # 18
comptime H_NGEOM = HumanoidModel.NGEOM  # 18
comptime H_MC = HumanoidModel.MAX_CONTACTS  # 50
comptime H_NEQ = HumanoidModel.MAX_EQUALITY  # 0
comptime H_NTEN = HumanoidModel.MAX_TENDON  # 2
comptime H_NSITE = HumanoidModel.NSITE  # 0
comptime H_NEXCL = HumanoidModel.nexclude
comptime MD_2 = Dims[
    nq=H_NQ,
    nv=H_NV,
    nbody=H_NBODY,
    njoint=H_NJOINT,
    ngeom=H_NGEOM,
    nsite=H_NSITE,
    max_contacts=H_MC,
    nequality=H_NEQ,
    ntendon=H_NTEN,
    nexclude=H_NEXCL,
    nmesh_verts=0,
    npair=HumanoidModel.NPAIR,
    nact=HumanoidModel.NACT,
    nten=HumanoidModel.NTEN_F,
    nkey=HumanoidModel.NKEY,
]
comptime H_BATCH = 2



# ── D's model: THREE KINEMATIC TREES, and nothing else in this file has any ──
#
# ⚠⚠ WHY THIS ARM EXISTS. `ldl_factor`'s two GPU kernels are DIFFERENT CODE:
# the serial one calls `_ldl_factor_env` — the shared body
# `tests/physics3d/test_ldl_blocked.mojo` gates bit-exact against the dense
# path — while `_ldl_factor_fields_mt_kernel` carries its OWN transcription of
# the block restriction (`ldl.mojo:240`, its own `_dof_block` walk).
#
# That transcription had NO multi-tree gate anywhere. Walker2D and Humanoid
# above are SINGLE-TREE, so `_dof_block` returns one block spanning `[0, nv)`
# and every restriction is a no-op — both legs would agree on a completely
# broken partition. `test_ldl_blocked` covers the arithmetic but only on the
# CPU body.
#
# Comparing the two GPU kernels HERE, on a model with three trees, is what
# closes it: the serial leg is the gated body, so the `_mt` leg is being
# checked against something already known correct.
#
# ⚠ A slider (2 dof) plus two free boxes = 3 trees, 14 nv, NO MESHES — the
# same fixture `test_newton_freejoint_vs_cpu` uses, and cheap to compile.
comptime TREES_XML = """
<mujoco model="three trees">
  <option cone="pyramidal" timestep="0.002"/>
  <worldbody>
    <geom name="ground" type="plane" pos="0 0 0" size="4 4 1"/>
    <body name="slider" pos="0 0 0.30">
      <joint name="sx" type="slide" axis="1 0 0"/>
      <joint name="sz" type="slide" axis="0 0 1"/>
      <geom name="gs" type="sphere" size="0.05"/>
    </body>
    <body name="boxA" pos="0.60 0 0.05">
      <freejoint/>
      <geom name="ga" type="box" size="0.05 0.05 0.05"/>
    </body>
    <body name="boxB" pos="0.69 0 0.05">
      <freejoint/>
      <geom name="gb" type="box" size="0.05 0.05 0.05"/>
    </body>
  </worldbody>
</mujoco>
"""
comptime _tp = parse_xml(TREES_XML)
comptime TreesModel = ModelDefFromXML[
    xml=TREES_XML,
    nbody=_tp.NBODY, njoint=_tp.NJOINT, nq=_tp.NQ, nv=_tp.NV,
    ngeom=_tp.NGEOM, nact=_tp.NACT, ntex=_tp.NTEX, nmat=_tp.NMAT,
    nlight=_tp.NLIGHT, ncam=_tp.NCAM, nsite=_tp.NSITE,
    cone_type=ConeType.PYRAMIDAL, max_contacts=8,
    obs_dim_override=4, obs_qpos_skip=0, timestep=_tp.TIMESTEP,
]
comptime TMD = ModelDims[TreesModel]
comptime TNQ = TreesModel.NQ
comptime TNV = TreesModel.NV
comptime TNBODY = TreesModel.NBODY


def _cmp(
    name: String, a: TensorImpl[DTYPE], b: TensorImpl[DTYPE], n: Int
) raises:
    """Bit-exact comparison of the first n host elements (download first)."""
    var bad = 0
    for i in range(n):
        if a.data[i] != b.data[i]:
            if bad < 3:
                print(
                    "  DIFF ", name, " i=", i, ": ", a.data[i], " vs ",
                    b.data[i],
                )
            bad += 1
    if bad != 0:
        raise Error(name + ": not bit-exact")
    print("  PASS:", name, "bit-exact (serial vs PARALLEL)")


def test_walker2d_per_op() raises:
    print("--- A. Walker2D per-op _mt parity, BATCH=", BATCH, "---")
    var ctx = DeviceContext()

    var mf = Model[DTYPE, MD]()
    Walker2dModel.init_fields[DTYPE](ctx, mf)

    # Pseudo-random qpos/qvel (standard harness pattern; rootz lifted).
    var ds = Data[DTYPE, MD, BATCH]()
    var dp = Data[DTYPE, MD, BATCH]()
    for e in range(BATCH):
        for i in range(NQ):
            var qp = Scalar[DTYPE]((e * 5 + i * 3) % 5 - 2) / 40.0
            if i == 1:
                qp = 1.25
            ds.qpos.data[e * NQ + i] = qp
            dp.qpos.data[e * NQ + i] = qp
        for i in range(NV):
            var qv = Scalar[DTYPE]((e * 17 + i * 13) % 9 - 4) / 4.0
            ds.qvel.data[e * NV + i] = qv
            dp.qvel.data[e * NV + i] = qv
    ds.upload_all(ctx)
    dp.upload_all(ctx)

    var ss = DynamicsScratch[DTYPE, MD, BATCH]()
    var sp = DynamicsScratch[DTYPE, MD, BATCH]()
    ss.upload_all(ctx)
    sp.upload_all(ctx)

    # 1. FK
    forward_kinematics["gpu", DTYPE, BATCH=BATCH](ds, mf, ctx)
    forward_kinematics["gpu", DTYPE, BATCH=BATCH, PARALLEL=True](dp, mf, ctx)
    ds.xpos.download(ctx)
    ds.xquat.download(ctx)
    ds.xipos.download(ctx)
    dp.xpos.download(ctx)
    dp.xquat.download(ctx)
    dp.xipos.download(ctx)
    _cmp("walker2d FK xpos", ds.xpos, dp.xpos, BATCH * NBODY * 3)
    _cmp("walker2d FK xquat", ds.xquat, dp.xquat, BATCH * NBODY * 4)
    _cmp("walker2d FK xipos", ds.xipos, dp.xipos, BATCH * NBODY * 3)

    # 2. Body velocities
    compute_body_velocities["gpu", DTYPE, BATCH=BATCH](ds, mf, ctx)
    compute_body_velocities["gpu", DTYPE, BATCH=BATCH, PARALLEL=True](dp, mf, ctx)
    ds.xvel.download(ctx)
    ds.xangvel.download(ctx)
    dp.xvel.download(ctx)
    dp.xangvel.download(ctx)
    _cmp("walker2d bodyvel xvel", ds.xvel, dp.xvel, BATCH * NBODY * 3)
    _cmp("walker2d bodyvel xangvel", ds.xangvel, dp.xangvel, BATCH * NBODY * 3)

    # 3. subtree_com (no _mt variant — serial on both chains, sanity check)
    compute_subtree_com["gpu", DTYPE, BATCH=BATCH](ds, mf, ctx)
    compute_subtree_com["gpu", DTYPE, BATCH=BATCH](dp, mf, ctx)
    ds.subtree_com.download(ctx)
    dp.subtree_com.download(ctx)
    _cmp(
        "walker2d subtree_com (serial both)",
        ds.subtree_com, dp.subtree_com, BATCH * NBODY * 3,
    )

    # 4. cdof
    compute_cdof["gpu", DTYPE, BATCH=BATCH](ds, mf, ss, ctx)
    compute_cdof["gpu", DTYPE, BATCH=BATCH, PARALLEL=True](dp, mf, sp, ctx)
    ss.cdof.download(ctx)
    sp.cdof.download(ctx)
    _cmp("walker2d cdof", ss.cdof, sp.cdof, BATCH * NV * 6)

    # 5. CRBA mass matrix
    compute_mass_matrix["gpu", DTYPE, BATCH=BATCH](ds, mf, ss, ctx)
    compute_mass_matrix["gpu", DTYPE, BATCH=BATCH, PARALLEL=True](dp, mf, sp, ctx)
    ss.M.download(ctx)
    sp.M.download(ctx)
    _cmp("walker2d CRBA M", ss.M, sp.M, BATCH * NV * NV)

    # 6. LDL factor
    ldl_factor["gpu", DTYPE, BATCH=BATCH](mf, ss, ctx)
    ldl_factor["gpu", DTYPE, BATCH=BATCH, PARALLEL=True](mf, sp, ctx)
    ss.L.download(ctx)
    ss.D.download(ctx)
    sp.L.download(ctx)
    sp.D.download(ctx)
    _cmp("walker2d LDL L", ss.L, sp.L, BATCH * NV * NV)
    _cmp("walker2d LDL D", ss.D, sp.D, BATCH * NV)

    # LDL solve (F1's launch shape, 2026-09-08): serial thread-per-env vs a
    # block per env with a thread per kinematic tree. A deterministic,
    # non-zero right-hand side on BOTH scratches; `qacc_ws` bit-exact.
    for e in range(BATCH):
        for i in range(NV):
            var f_i = Scalar[DTYPE]((e * 7 + i * 5) % 11 - 5) / 3.0
            ss.fnet.data[e * NV + i] = f_i
            sp.fnet.data[e * NV + i] = f_i
    ss.fnet.upload(ctx)
    sp.fnet.upload(ctx)
    ldl_solve["gpu", DTYPE, BATCH=BATCH](mf, ss, ctx)
    ldl_solve["gpu", DTYPE, BATCH=BATCH, PARALLEL=True](mf, sp, ctx)
    ss.qacc_ws.download(ctx)
    sp.qacc_ws.download(ctx)
    _cmp("walker2d LDL solve x", ss.qacc_ws, sp.qacc_ws, BATCH * NV)

    # 7. M^-1 from LDL
    compute_m_inv["gpu", DTYPE, BATCH=BATCH](mf, ss, ctx)
    compute_m_inv["gpu", DTYPE, BATCH=BATCH, PARALLEL=True](mf, 
        sp, ctx
    )
    ss.m_inv.download(ctx)
    sp.m_inv.download(ctx)
    _cmp("walker2d M^-1", ss.m_inv, sp.m_inv, BATCH * NV * NV)

    # 8. RNE bias forces
    compute_bias_forces_rne["gpu", DTYPE, BATCH=BATCH](ds, mf, ss, ctx)
    compute_bias_forces_rne["gpu", DTYPE, BATCH=BATCH, PARALLEL=True](dp, mf, sp, ctx)
    ss.bias.download(ctx)
    sp.bias.download(ctx)
    _cmp("walker2d RNE bias", ss.bias, sp.bias, BATCH * NV)


def test_three_trees_ldl() raises:
    """D. THREE TREES: the block-restricted LDL / M^-1, serial GPU vs _mt."""
    print("--- D. ThreeTrees LDL/M^-1 _mt parity (the MULTI-TREE arm) ---")
    var ctx = DeviceContext()

    var mf = Model[DTYPE, TMD]()
    TreesModel.init_fields[DTYPE](ctx, mf)

    var ds = Data[DTYPE, TMD, BATCH]()
    var dp = Data[DTYPE, TMD, BATCH]()
    for e in range(BATCH):
        for i in range(TNQ):
            var qp = Scalar[DTYPE]((e * 5 + i * 3) % 5 - 2) / 40.0
            ds.qpos.data[e * TNQ + i] = qp
            dp.qpos.data[e * TNQ + i] = qp
        # ⚠ THE FREE JOINTS NEED A UNIT QUATERNION. qpos for a free joint is
        # (x, y, z, W, x, y, z) — W FIRST — and a zero quaternion is
        # degenerate: FK normalises it into a NaN pose and the comparison
        # below becomes NaN-vs-NaN, which is not "bit-exact", it is nothing.
        for j in range(2):
            var qadr = 2 + j * 7
            ds.qpos.data[e * TNQ + qadr + 3] = Scalar[DTYPE](1)
            dp.qpos.data[e * TNQ + qadr + 3] = Scalar[DTYPE](1)
        for i in range(TNV):
            var qv = Scalar[DTYPE]((e * 17 + i * 13) % 9 - 4) / 4.0
            ds.qvel.data[e * TNV + i] = qv
            dp.qvel.data[e * TNV + i] = qv
    ds.upload_all(ctx)
    dp.upload_all(ctx)

    var ss = DynamicsScratch[DTYPE, TMD, BATCH]()
    var sp = DynamicsScratch[DTYPE, TMD, BATCH]()
    ss.upload_all(ctx)
    sp.upload_all(ctx)

    forward_kinematics["gpu", DTYPE, BATCH=BATCH](ds, mf, ctx)
    forward_kinematics["gpu", DTYPE, BATCH=BATCH, PARALLEL=True](dp, mf, ctx)
    compute_body_velocities["gpu", DTYPE, BATCH=BATCH](ds, mf, ctx)
    compute_body_velocities["gpu", DTYPE, BATCH=BATCH, PARALLEL=True](dp, mf, ctx)
    compute_subtree_com["gpu", DTYPE, BATCH=BATCH](ds, mf, ctx)
    compute_subtree_com["gpu", DTYPE, BATCH=BATCH](dp, mf, ctx)
    compute_cdof["gpu", DTYPE, BATCH=BATCH](ds, mf, ss, ctx)
    compute_cdof["gpu", DTYPE, BATCH=BATCH, PARALLEL=True](dp, mf, sp, ctx)
    compute_mass_matrix["gpu", DTYPE, BATCH=BATCH](ds, mf, ss, ctx)
    compute_mass_matrix["gpu", DTYPE, BATCH=BATCH, PARALLEL=True](dp, mf, sp, ctx)
    ss.M.download(ctx)
    sp.M.download(ctx)
    _cmp("trees CRBA M", ss.M, sp.M, BATCH * TNV * TNV)

    # ⚠ THE POINT OF THE ARM. Serial calls `_ldl_factor_env`; `_mt` runs its
    # own block walk. On a single-tree model these agree trivially.
    ldl_factor["gpu", DTYPE, BATCH=BATCH](mf, ss, ctx)
    ldl_factor["gpu", DTYPE, BATCH=BATCH, PARALLEL=True](mf, sp, ctx)
    ss.L.download(ctx)
    ss.D.download(ctx)
    sp.L.download(ctx)
    sp.D.download(ctx)
    _cmp("trees LDL L", ss.L, sp.L, BATCH * TNV * TNV)
    _cmp("trees LDL D", ss.D, sp.D, BATCH * TNV)

    # LDL solve (F1's launch shape, 2026-09-08): serial thread-per-env vs a
    # block per env with a thread per kinematic tree. A deterministic,
    # non-zero right-hand side on BOTH scratches; `qacc_ws` bit-exact.
    for e in range(BATCH):
        for i in range(TNV):
            var f_i = Scalar[DTYPE]((e * 7 + i * 5) % 11 - 5) / 3.0
            ss.fnet.data[e * TNV + i] = f_i
            sp.fnet.data[e * TNV + i] = f_i
    ss.fnet.upload(ctx)
    sp.fnet.upload(ctx)
    ldl_solve["gpu", DTYPE, BATCH=BATCH](mf, ss, ctx)
    ldl_solve["gpu", DTYPE, BATCH=BATCH, PARALLEL=True](mf, sp, ctx)
    ss.qacc_ws.download(ctx)
    sp.qacc_ws.download(ctx)
    _cmp("trees LDL solve x", ss.qacc_ws, sp.qacc_ws, BATCH * TNV)

    compute_m_inv["gpu", DTYPE, BATCH=BATCH](mf, ss, ctx)
    compute_m_inv["gpu", DTYPE, BATCH=BATCH, PARALLEL=True](mf, sp, ctx)
    ss.m_inv.download(ctx)
    sp.m_inv.download(ctx)
    _cmp("trees M^-1", ss.m_inv, sp.m_inv, BATCH * TNV * TNV)

    # RNE on the multi-tree model (§13.47): three bodies hang off the world,
    # so the cooperative kernel's level-parallel backward pass has to skip
    # body 0 as the serial pass does, and the free joints exercise the
    # 6-dof branch of the forward pass under the shared body -> joint map.
    compute_bias_forces_rne["gpu", DTYPE, BATCH=BATCH](ds, mf, ss, ctx)
    compute_bias_forces_rne["gpu", DTYPE, BATCH=BATCH, PARALLEL=True](dp, mf, sp, ctx)
    ss.bias.download(ctx)
    sp.bias.download(ctx)
    _cmp("trees RNE bias", ss.bias, sp.bias, BATCH * TNV)

    # ⚠⚠ NON-VACUITY: the model must actually HAVE more than one tree, or this
    # whole arm is Walker2D again with different numbers. `M` must be BLOCK
    # DIAGONAL — the slider's 2 dofs and the two boxes' 6 each never couple —
    # so a cross-block entry being non-zero would mean the partition this arm
    # exists to check does not describe the model.
    var cross = 0
    var nonzero_diag = 0
    for i in range(TNV):
        for j in range(TNV):
            var v = ss.M.data[i * TNV + j]
            var bi = 0 if i < 2 else (1 if i < 8 else 2)
            var bj = 0 if j < 2 else (1 if j < 8 else 2)
            if bi != bj:
                if v != 0:
                    cross += 1
            elif i == j and v != 0:
                nonzero_diag += 1
    print("    M: ", nonzero_diag, "non-zero diagonal entries,", cross,
          "cross-block non-zeros (must be 0)")
    if cross != 0:
        raise Error(
            "trees: M has cross-block entries — the three trees are coupled,"
            " so this arm is not testing a multi-tree partition at all."
        )
    if nonzero_diag < TNV:
        raise Error("trees: M's diagonal has zeros — the model is degenerate")
    print("  PASS: three independent tree blocks, both legs agree bit-exact")


def _humanoid_qpos(e: Int, i: Int) -> Scalar[DTYPE]:
    """Free joint pose + hinge angles (same shape as the equality/tendon
    fields gate harness): identity quaternion, feet near the floor, varied
    hinge angles per env."""
    if i == 0:
        return Scalar[DTYPE](0.02) * Scalar[DTYPE](e)
    if i == 1:
        return Scalar[DTYPE](0)
    if i == 2:
        return Scalar[DTYPE](1.24)
    if i == 3:
        return Scalar[DTYPE](1)  # identity quaternion (w first)
    if i <= 6:
        return Scalar[DTYPE](0)
    if i == 7:
        return Scalar[DTYPE](0.05) + Scalar[DTYPE](0.01) * Scalar[DTYPE](e)
    if i == 8:
        return Scalar[DTYPE](-0.1)
    if i == 9:
        return Scalar[DTYPE](0.05)
    if i == 10 or i == 14:
        return Scalar[DTYPE](-0.1)
    if i == 11 or i == 15:
        return Scalar[DTYPE](-0.1)
    if i == 12 or i == 16:
        return Scalar[DTYPE](-0.05)
    if i == 13 or i == 17:
        return Scalar[DTYPE](-0.15)
    if i == 20 or i == 23:
        return Scalar[DTYPE](-0.3)
    return Scalar[DTYPE](0.1) + Scalar[DTYPE](0.01) * Scalar[DTYPE](e)


def test_humanoid_fk_bodyvel() raises:
    print("--- B. Humanoid FK/bodyvel _mt parity (NBODY=", H_NBODY, ") ---")
    var ctx = DeviceContext()

    var mf = Model[DTYPE, MD_2]()
    HumanoidModel.init_fields[DTYPE](ctx, mf)

    var ds = Data[DTYPE, MD_2, H_BATCH]()
    var dp = Data[DTYPE, MD_2, H_BATCH]()
    for e in range(H_BATCH):
        for i in range(H_NQ):
            var qp = _humanoid_qpos(e, i)
            ds.qpos.data[e * H_NQ + i] = qp
            dp.qpos.data[e * H_NQ + i] = qp
        for i in range(H_NV):
            var qv = Scalar[DTYPE]((e * 17 + i * 13) % 9 - 4) / 4.0
            ds.qvel.data[e * H_NV + i] = qv
            dp.qvel.data[e * H_NV + i] = qv
    ds.upload_all(ctx)
    dp.upload_all(ctx)

    forward_kinematics["gpu", DTYPE, BATCH=H_BATCH](ds, mf, ctx)
    forward_kinematics["gpu", DTYPE, BATCH=H_BATCH, PARALLEL=True](dp, mf, ctx)
    ds.xpos.download(ctx)
    ds.xquat.download(ctx)
    ds.xipos.download(ctx)
    dp.xpos.download(ctx)
    dp.xquat.download(ctx)
    dp.xipos.download(ctx)
    _cmp("humanoid FK xpos", ds.xpos, dp.xpos, H_BATCH * H_NBODY * 3)
    _cmp("humanoid FK xquat", ds.xquat, dp.xquat, H_BATCH * H_NBODY * 4)
    _cmp("humanoid FK xipos", ds.xipos, dp.xipos, H_BATCH * H_NBODY * 3)

    compute_body_velocities["gpu", DTYPE, BATCH=H_BATCH](ds, mf, ctx)
    compute_body_velocities["gpu", DTYPE, BATCH=H_BATCH, PARALLEL=True](dp, mf, ctx)
    ds.xvel.download(ctx)
    ds.xangvel.download(ctx)
    dp.xvel.download(ctx)
    dp.xangvel.download(ctx)
    _cmp("humanoid bodyvel xvel", ds.xvel, dp.xvel, H_BATCH * H_NBODY * 3)
    _cmp(
        "humanoid bodyvel xangvel",
        ds.xangvel, dp.xangvel, H_BATCH * H_NBODY * 3,
    )


comptime WARP_HERE: Bool = default_accelerator().is_nvidia_gpu()
# On the world's largest value (at least 1).
comptime WARP_BAR = 2e-5


def _apart(a: Scalar[DTYPE], b: Scalar[DTYPE], big: Float64) -> Bool:
    comptime if WARP_HERE:
        return not (abs(Float64(a) - Float64(b)) <= WARP_BAR * big)
    else:
        return a != b


def test_rk4_integrator_parallel() raises:
    comptime N_STEPS = 3
    print("--- C. RK4Integrator PARALLEL_GPU parity WITH CONTACTS ---")
    var ctx = DeviceContext()

    var mf = Model[DTYPE, MD]()
    Walker2dModel.init_fields[DTYPE](ctx, mf)

    var ds = Data[DTYPE, MD, BATCH]()
    var dp = Data[DTYPE, MD, BATCH]()
    for e in range(BATCH):
        for i in range(NQ):
            var qp = Scalar[DTYPE]((e * 5 + i * 3) % 5 - 2) / 40.0
            if i == 1:
                qp = 1.10  # feet penetrating -> contacts
            ds.qpos.data[e * NQ + i] = qp
            dp.qpos.data[e * NQ + i] = qp
        for i in range(NV):
            var qv = Scalar[DTYPE]((e * 7 + i * 5) % 7 - 3) / 20.0
            if i == 1:
                qv = -0.5
            var qf = Scalar[DTYPE]((e * 13 + i * 9) % 9 - 4) / 4.0
            ds.qvel.data[e * NV + i] = qv
            ds.qfrc.data[e * NV + i] = qf
            dp.qvel.data[e * NV + i] = qv
            dp.qfrc.data[e * NV + i] = qf
    ds.upload_all(ctx)
    dp.upload_all(ctx)

    var integ_s = RK4Integrator[DTYPE, MD, CONE, BATCH=BATCH]()
    integ_s.prepare_gpu(ctx)
    var integ_p = RK4Integrator[DTYPE, MD, CONE, BATCH=BATCH, PARALLEL_GPU=True]()
    integ_p.prepare_gpu(ctx)

    for step in range(N_STEPS):
        integ_s.step["gpu"](ds, mf, ctx)
        integ_p.step["gpu"](dp, mf, ctx)

        ds.qpos.download(ctx)
        ds.qvel.download(ctx)
        ds.qacc.download(ctx)
        ds.contacts.download(ctx)
        ds.meta.download(ctx)
        dp.qpos.download(ctx)
        dp.qvel.download(ctx)
        dp.qacc.download(ctx)
        dp.contacts.download(ctx)
        dp.meta.download(ctx)

        var bad = 0
        var ncon_seen = 0
        for e in range(BATCH):
            var nc_s = Int(
                ds.meta.data[e * METADATA_SIZE + META_IDX_NUM_CONTACTS]
            )
            var nc_p = Int(
                dp.meta.data[e * METADATA_SIZE + META_IDX_NUM_CONTACTS]
            )
            if nc_s != nc_p:
                print(
                    "  ncon mismatch env", e, ": serial", nc_s, " parallel",
                    nc_p,
                )
                bad += 1
                continue
            ncon_seen += nc_s
            # the scales of the bar: the world's largest state, and force
            var big = Float64(1)
            for i in range(NV):
                big = max(big, abs(Float64(ds.qacc.data[e * NV + i])))
            var big_c = Float64(1)
            for k in range(nc_s * CONTACT_SIZE):
                big_c = max(
                    big_c,
                    abs(Float64(ds.contacts.data[e * MC * CONTACT_SIZE + k])),
                )
            for i in range(NQ):
                if _apart(ds.qpos.data[e * NQ + i], dp.qpos.data[e * NQ + i], big):
                    if bad < 4:
                        print(
                            "  qpos diff e", e, "i", i, ":",
                            ds.qpos.data[e * NQ + i], "vs",
                            dp.qpos.data[e * NQ + i],
                        )
                    bad += 1
            for i in range(NV):
                if _apart(ds.qvel.data[e * NV + i], dp.qvel.data[e * NV + i], big):
                    bad += 1
                if _apart(ds.qacc.data[e * NV + i], dp.qacc.data[e * NV + i], big):
                    bad += 1
            for c in range(nc_s):
                for k in range(CONTACT_SIZE):
                    var idx = e * MC * CONTACT_SIZE + c * CONTACT_SIZE + k
                    if _apart(ds.contacts.data[idx], dp.contacts.data[idx], big_c):
                        bad += 1
        if bad != 0:
            raise Error(
                "step " + String(step) + ": RK4 PARALLEL_GPU parity mismatch"
            )
        if ncon_seen == 0:
            raise Error("no contacts at step " + String(step) + " — vacuous")
        print(
            "  PASS: step", step,
            ": qpos/qvel/qacc + contact records, bit-exact:", not WARP_HERE,
            " contacts:", ncon_seen,
        )


def main() raises:
    test_walker2d_per_op()
    test_three_trees_ldl()
    test_humanoid_fk_bodyvel()
    test_rk4_integrator_parallel()
    print("test_fields_mt_parity: ALL PASS")
