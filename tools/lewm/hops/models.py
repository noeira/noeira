"""The five published PushT checkpoints behind one interface (hops probe).

    lewm         quentinll/lewm-pusht                         (LeWM, no actor)
    intact       INTACT-JEPA/INTACT, single task, seed 3072   (actor reads a_{-1})
    intact_hf    same, history-free                           (the one noeira ported)
    sadl_intact  DavidSunok/SADL, single task, seed 3072
    sadl_lewm    DavidSunok/SADL, single task, seed 3072      (its actor is untrained)

The LeWM modules come from `tools/lewm/dump_lewm_reference.py` (gated against
the published model); SADL's shared predictor / actor core is imported from
`references/SADL`. Every state dict loads STRICT, with `weights_only=True`.
Latents are Z (after the projector: what the planners use) and H (the encoder
CLS before it: what SADL regularises).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from tools.lewm import dump_lewm_reference as R  # noqa: E402

CKPT = Path.home() / ".cache/noeira/lewm_pusht/hops/ckpt"
SADL_SRC = REPO / "references/SADL/src/model"
NAMES = ("lewm", "intact", "intact_hf", "sadl_intact", "sadl_lewm")
CTX, HORIZON, ACT = 3, 5, 10


def _mlp_actor(inputs: int):
    layers = [torch.nn.Linear(inputs, 1024), torch.nn.LayerNorm(1024), torch.nn.GELU()]
    for _ in range(2):
        layers += [torch.nn.Dropout(0.0), torch.nn.Linear(1024, 1024),
                   torch.nn.LayerNorm(1024), torch.nn.GELU()]
    return torch.nn.Sequential(*layers, torch.nn.Linear(1024, 2 * ACT))


def _vit_names(k: str, want: set[str]) -> str:
    """A ViT key under whichever transformers naming the installed library uses."""
    if k in want:
        return k
    for a, b in R._VIT_4_TO_5:
        m = re.sub(a, b, k)
        if m in want:
            return m
    five_to_four = {"attention.q_proj": "attention.attention.query", "attention.k_proj": "attention.attention.key",
                    "attention.v_proj": "attention.attention.value", "attention.o_proj": "attention.output.dense",
                    "mlp.fc1": "intermediate.dense", "mlp.fc2": "output.dense"}
    m = k.replace("encoder.layers.", "encoder.encoder.layer.")
    for a, b in five_to_four.items():
        m = m.replace(a, b)
    return m


class Model:
    def __init__(self, name: str, device: str):
        self.name, self.device = name, device
        config = json.loads((CKPT / "lewm/config.json").read_text())
        m = R.build_model(config)
        m.encoder.set_attn_implementation("sdpa")
        f = CKPT / name / ("weights.pt" if name == "lewm" else "weights_epoch_1.pt")
        sd = torch.load(f, map_location="cpu", weights_only=True)
        actor = {k[len("intent_actor."):]: v for k, v in sd.items() if k.startswith("intent_actor.")}
        sd = {k: v for k, v in sd.items() if not k.startswith("intent_actor.")}
        self.sadl = name.startswith("sadl")
        self.has_actor = name in ("intact", "intact_hf", "sadl_intact")
        self.reads_history = name in ("intact", "sadl_intact")
        if self.sadl:
            sys.path.insert(0, str(SADL_SRC))
            import shared_model as S
            core = S.SharedCore(192, 2, 4)
            m.predictor = S.SharedPredictor(192, core)
            m.shared_core = core
            self.actor = S.SharedActor(192, ACT, 576, 4, False, core)
            sd = {k.replace("action_encoder.base.", "action_encoder."): v for k, v in sd.items()}
            self.actor.load_state_dict(actor, strict=True)
        elif self.has_actor:
            self.actor = torch.nn.Module()
            self.actor.net = _mlp_actor(768 if name == "intact" else 576)
            self.actor.load_state_dict(actor, strict=True)
        want = set(m.state_dict())
        m.load_state_dict({_vit_names(k.replace(".modulation.", ".adaLN_modulation."), want): v
                           for k, v in sd.items()}, strict=True)
        self.m = m.to(device).eval().requires_grad_(False)
        if hasattr(self, "actor"):
            self.actor = self.actor.to(device).eval().requires_grad_(False)
        self.mean = torch.tensor(R.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(R.IMAGENET_STD, device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def encode(self, u8: torch.Tensor):
        """(B, 224, 224, 3) uint8 -> (H, Z), both (B, 192)."""
        x = (u8.to(self.device).permute(0, 3, 1, 2).float() / 255.0 - self.mean) / self.std
        h = self.m.encoder(x).last_hidden_state[:, 0]
        return h, self.m.projector(h)

    def embed(self, a):
        return self.m.action_encoder(a)

    def predict(self, z, ae):
        p = self.m.predictor(z, ae)
        b, t, d = p.shape
        return self.m.pred_proj(p.reshape(b * t, d)).reshape(b, t, d)

    def act(self, z, goal, prev):
        i = goal - z
        if self.sadl:
            return self.actor(z, i, self.embed(prev[:, None])[:, 0])[0]
        slots = [z, i, z * i] + ([self.embed(prev[:, None])[:, 0]] if self.reads_history else [])
        return self.actor.net(torch.cat(slots, -1)).chunk(2, -1)[0]

    @torch.inference_mode()
    def direct(self, z0, goal, prev):
        """INTACT's `jepa.get_action`: ((B, 5, 10) normalised plan, z it predicts at the end), zero search."""
        embs, acts, plan = z0[:, None], prev[:, None], []
        for _ in range(HORIZON):
            a = self.act(embs[:, -1], goal, acts[:, -1])
            plan.append(a)
            n = min(CTX, embs.size(1), acts.size(1))
            ctx = acts[:, -n:].clone()
            ctx[:, -1] = a
            embs = torch.cat([embs, self.predict(embs[:, -n:], self.embed(ctx))[:, -1:]], 1)
            acts = torch.cat([acts, a[:, None]], 1)
        return torch.stack(plan, 1), embs[:, -1]

    @torch.inference_mode()
    def terminal(self, z0, plans):
        """LeWM's rollout: z after 5 blocks for (B, 5, 10) plans, context z_j beside a_j."""
        embs, ae = z0[:, None], self.embed(plans)
        for k in range(HORIZON):
            lo = max(0, k + 1 - CTX)
            embs = torch.cat([embs, self.predict(embs[:, lo:k + 1], ae[:, lo:k + 1])[:, -1:]], 1)
        return embs[:, -1]

    @torch.inference_mode()
    def cem(self, z0, goal, gen, samples=300, iters=30, topk=30):
        """swm's CEMSolver for one start: returns (plan mean (5, 10), its elites' mean cost)."""
        mean = torch.zeros(HORIZON, ACT, device=self.device)
        std = torch.ones_like(mean)
        z = z0[None].expand(samples, -1)
        for _ in range(iters):
            c = mean + std * torch.randn(samples, HORIZON, ACT, generator=gen).to(self.device)
            c[0] = mean
            cost = (self.terminal(z, c) - goal).square().sum(-1)
            v, i = cost.topk(topk, largest=False)
            mean, std = c[i].mean(0), c[i].std(0)
        return mean, float(v.mean())
