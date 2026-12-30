"""ActorStep — the policy's update through the frozen world model.

`PolicyTrainer.update`'s actor half: imagine H steps (`imagination.sm_imagine`),
loss = −J / H, `clip_grad_norm(1.0)` then `clip_grad_value(0.1)` over the
policy, Adam(lr, β = (0.9, 0.95)). Returns the rollout (the critic fits on it,
on the same target) and the pre-clip gradient norm. On "gpu" the batch and
tables must already be on the device.
"""

from std.random import random_ui64

from max.gpu.host import DeviceContext

from noeira.deep_agents.supermimic.kinematics import FP
from noeira.deep_agents.supermimic.lanes import sm_clamp, tp
from noeira.deep_agents.supermimic.config import SMConfigT, SMCriticOf, SMPolicyOf, SMWorldModelOf
from noeira.deep_agents.supermimic.imagination import SMImagBatch, SMImagOut, sm_imagine_dyn
from noeira.deep_agents.supermimic.sim_dynamics import SMDynamics, SMWorldModelDynamics
from noeira.deep_agents.supermimic.tables import SMTables
from noeira.nn.constants import DT
from noeira.nn.core.initializer import Zero
from noeira.nn.core.param import ParamVisitor
from noeira.nn.core.tensor import Tensor
from noeira.nn.optimizer.adam import Adam
from noeira.nn.optimizer.grad_clip import clip_grad_norm
from noeira.nn.optimizer.muon import Muon


comptime SM_CLIP_NORM: Float64 = 1.0
comptime SM_CLIP_VALUE: Float64 = 0.1


struct ClipValue(ParamVisitor):
    """`torch`'s `clip_grad_value_`: every gradient element into [−c, c], on
    the model's target."""
    var c: Scalar[DT]

    def __init__(out self, c: Scalar[DT]):
        self.c = c

    def visit[target: StaticString, N: Int](
        mut self, name: String, mut param: Tensor, mut grad: Tensor,
        mut m: Tensor, mut v: Tensor, apply_decay: Bool, ctx: Optional[DeviceContext[]],
    ) raises:
        sm_clamp[target](ctx, N, tp[target](grad), self.c)


struct ActorStep[C: SMConfigT](Movable):
    """On "gpu" the optimiser adopts the policy into its arena at the first
    step (one fused clip; see `WorldModelUpdateStep`)."""
    var opt: Adam
    var adopted: Bool
    var muon: Muon            # the encoder's and decoder's hidden matrices when `muon_on`
    var muon_on: Bool
    var clip_div: Float64     # both clips' limits are divided by this; 1 = the limits on our −J / H (`--pi-clip-div`)

    def __init__(out self):
        self.opt = Adam(lr=Scalar[DT](Self.C.DEF_LR), beta1=Scalar[DT](0.9), beta2=Scalar[DT](0.95))
        self.adopted = False
        self.muon = Muon(Scalar[DT](Self.C.DEF_LR))
        self.muon_on = False
        self.clip_div = 1.0

    def __init__(out self, *, deinit move: Self):
        self.opt = move.opt^
        self.adopted = move.adopted
        self.muon = move.muon^
        self.muon_on = move.muon_on
        self.clip_div = move.clip_div

    def step[target: StaticString, N: Int](
        mut self,
        mut wm: SMWorldModelOf[Self.C],
        mut pol: SMPolicyOf[Self.C],
        mut critic: SMCriticOf[Self.C],
        mut tb: SMTables[DT],
        mut ib: SMImagBatch[Self.C.ROBOT],
        obs_noise: Bool,
        ctx: Optional[DeviceContext[]] = None,
        skip: Optional[FP[DT]] = None,
        analytic_term: Bool = False,
        v_max: Float64 = 0.0,
    ) raises -> Tuple[SMImagOut[Self.C.ROBOT], Float64]:
        var fnet = SMCriticOf[Self.C].make[target, Zero](ctx)      # unused; Zero draws nothing
        return self.step_v[target, N](wm, pol, critic, fnet, False, Self.C.DEF_GAMMA, tb, ib, obs_noise, ctx, skip, analytic_term, v_max)

    def step_v[target: StaticString, N: Int](
        mut self,
        mut wm: SMWorldModelOf[Self.C],
        mut pol: SMPolicyOf[Self.C],
        mut critic: SMCriticOf[Self.C],
        mut fnet: SMCriticOf[Self.C],
        factored: Bool,
        gamma: Float64,
        mut tb: SMTables[DT],
        mut ib: SMImagBatch[Self.C.ROBOT],
        obs_noise: Bool,
        ctx: Optional[DeviceContext[]] = None,
        skip: Optional[FP[DT]] = None,
        analytic_term: Bool = False,
        v_max: Float64 = 0.0,
        act_clip: Float64 = 0.0,
    ) raises -> Tuple[SMImagOut[Self.C.ROBOT], Float64]:
        """`step_dyn` through the learned world model."""
        var dyn = SMWorldModelDynamics()
        return self.step_dyn[target, N](
            wm, pol, critic, fnet, factored, gamma, tb, ib, dyn, obs_noise, ctx, skip, analytic_term, v_max, act_clip
        )

    def step_dyn[target: StaticString, N: Int, DYN: SMDynamics](
        mut self,
        mut wm: SMWorldModelOf[Self.C],
        mut pol: SMPolicyOf[Self.C],
        mut critic: SMCriticOf[Self.C],
        mut fnet: SMCriticOf[Self.C],
        factored: Bool,
        gamma: Float64,
        mut tb: SMTables[DT],
        mut ib: SMImagBatch[Self.C.ROBOT],
        mut dyn: DYN,
        obs_noise: Bool,
        ctx: Optional[DeviceContext[]] = None,
        skip: Optional[FP[DT]] = None,
        analytic_term: Bool = False,
        v_max: Float64 = 0.0,
        act_clip: Float64 = 0.0,
    ) raises -> Tuple[SMImagOut[Self.C.ROBOT], Float64]:
        """`step` with the imagination's discount and value given: the
        factored critic (`factored.mojo`) when `factored`; `act_clip`, the
        per-lane clip of the action gradient (`action_clip.mojo`), 0 = none;
        `dyn`, what moves the state (`sim_dynamics.mojo`)."""
        comptime if target == "gpu":
            if not self.adopted:
                self.opt.adopt[target](pol, ctx)
                self.adopted = True
        pol.zero_grad[target](ctx)
        var seed = UInt32(random_ui64(1, 0xFFFFFFFF)) if obs_noise else UInt32(0)
        var o = sm_imagine_dyn[Self.C, N, target](wm, pol, critic, fnet, factored, tb, ib, dyn, gamma, True, seed, ctx, skip, analytic_term, v_max, act_clip=act_clip)
        var gn = self.opt.clip_grads[target](pol, Scalar[DT](SM_CLIP_NORM / self.clip_div), ctx)
        var cv = ClipValue(Scalar[DT](SM_CLIP_VALUE / self.clip_div))
        pol.for_each_param[target](cv, ctx)
        if self.muon_on:          # after both clips, before Adam: it spends its matrices' gradients
            self.muon.lr = self.opt.lr
            self.muon.step[target](pol, ctx)
        self.opt.step[target](pol, ctx)
        return (o^, Float64(gn))
