"""ActStep — the policy over the simulator lanes.

`a = decoder([tanh(encoder(goal ⊙ gscale)), hist ⊙ oscale])` for L lanes,
from each lane's 10-step observation history (oldest first, obs order) and
goal window. Inputs and output are `nn` tensors on `target` (device buffers
on "gpu"); the scale/flatten steps are `lanes.mojo` phases.
"""

from max.gpu.host import DeviceContext

from noeira.deep_agents.supermimic.config import SMConfigT, SMPolicyOf
from noeira.deep_agents.supermimic.kinematics import FP
from noeira.deep_agents.supermimic.lanes import (
    sm_dec_in, sm_enc_in, sm_ori_put, sm_ref_skip, sm_sym_dec_in, sm_sym_enc_in, sm_sym_out, talloc, tp,
)
from noeira.deep_agents.supermimic.robot import SM_POLICY_ROWS, SM_POLICY_SYM, SMDims
from noeira.nn.constants import DT
from noeira.nn.core.tensor import TensorImpl
from noeira.nn.core.tensor_refs import TensorRefs


struct ActStep[C: SMConfigT](Movable):
    def __init__(out self):
        pass

    def __init__(out self, *, deinit move: Self):
        pass

    def step[target: StaticString, L: Int](
        mut self, mut pol: SMPolicyOf[Self.C], mut hist: TensorImpl[DT], mut goals: TensorImpl[DT],
        ctx: Optional[DeviceContext[]] = None, skip: Optional[FP[DT]] = None,
        ori: Optional[FP[DT]] = None, mirror: Optional[FP[DT]] = None,
    ) raises -> TensorImpl[DT]:
        """`hist` [L · 10 · OBS], `goals` [L · GOAL] → actions [L · n]. With
        `skip` (1 / action scale per joint, on `target`): the reference skip,
        `lanes.sm_ref_skip`. `ori` [L · 6], on `target`: the orientation
        input of a `-D SM_POLICY_ORI=1` build (the envs' `ori_p`). `mirror`, on `target`: the
        joints' mirror table a `-D SM_POLICY_SYM=1` build needs."""
        comptime R = Self.C.ROBOT
        comptime D = SMDims[R]
        comptime M = L * SM_POLICY_ROWS
        comptime if SM_POLICY_SYM:
            if not mirror:
                raise Error("ActStep: this build's policy is symmetric (SM_POLICY_SYM): give `mirror`")
        var ein = talloc[target](M * D.GOAL, ctx)
        sm_enc_in[target, R](ctx, L, tp[target](goals), tp[target](ein))
        comptime if SM_POLICY_SYM:
            sm_sym_enc_in[target, R](ctx, L, tp[target](ein), mirror.value())
        var z = talloc[target](M * D.LATENT, ctx)
        pol.enc.forward[target, M](TensorRefs[1, _, DT](ein), z, ctx)
        var din = talloc[target](M * D.DEC_IN, ctx)
        sm_dec_in[target, R](ctx, L, tp[target](z), tp[target](hist), D.OBS, D.HIST * D.OBS, tp[target](din))
        comptime if D.ORI > 0:
            if not ori:
                raise Error("ActStep: this build's policy sees the reference's orientation (SM_POLICY_ORI): give `ori`")
            sm_ori_put[target, R](ctx, L, ori.value(), tp[target](din))
        var a = talloc[target](L * R.NDOF, ctx)
        comptime if SM_POLICY_SYM:
            sm_sym_dec_in[target, R](ctx, L, tp[target](z), tp[target](din), mirror.value())
            var a2 = talloc[target](M * R.NDOF, ctx)
            pol.dec.forward[target, M](TensorRefs[1, _, DT](din), a2, ctx)
            sm_sym_out[target, R](ctx, L, tp[target](a2), tp[target](a), mirror.value())
        else:
            pol.dec.forward[target, L](TensorRefs[1, _, DT](din), a, ctx)
        if skip:
            sm_ref_skip[target, R](ctx, L, tp[target](goals), skip.value(), tp[target](a))
        return a^
