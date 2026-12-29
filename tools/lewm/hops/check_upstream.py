"""`models.py` against the authors' own planning code (INTACT's and SADL's `jepa.py`) on the same weights.

    python tools/lewm/hops/check_upstream.py intact|intact_hf|sadl_intact      (one per process: both files are `jepa`)
"""
import importlib.util
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import REPO, Model  # noqa: E402

name = sys.argv[1]
src = REPO / ("references/SADL/src/model" if name.startswith("sadl") else "references/INTACT-JEPA-main")
sys.path.insert(0, str(src))
spec = importlib.util.spec_from_file_location("jepa", src / "jepa.py")
J = importlib.util.module_from_spec(spec)
spec.loader.exec_module(J)

m = Model(name, "cpu")


class Actor(torch.nn.Module):                      # upstream calls action_mean(z, intent, previous embedding)
    def __init__(self):
        super().__init__()
        self.inner, self.embed_dim, self.action_dim = m.actor, 192, 10

    def action_mean(self, z, i, prev):
        if m.sadl:
            return self.inner.action_mean(z, i, prev)
        return self.inner.net(torch.cat([z, i, z * i] + ([prev] if m.reads_history else []), -1)).chunk(2, -1)[0]


up = J.JEPA(m.m.encoder, m.m.predictor, m.m.action_encoder, m.m.projector, m.m.pred_proj, Actor()).eval()
g = torch.Generator().manual_seed(0)
u = torch.randint(0, 255, (8, 224, 224, 3), dtype=torch.uint8, generator=g)
x = ((u.permute(0, 3, 1, 2).float() / 255 - m.mean) / m.std)[:, None]
prev = torch.randn(4, 10, generator=g)
with torch.inference_mode():
    info = {"pixels": x[:4], "goal": x[4:], "action": prev[:, None]}
    theirs = up.get_action(dict(info), horizon=5)
    z = m.encode(u)[1]
    ours, end = m.direct(z[:4], z[4:], prev)
    print(f"{name}: Direct max |d| {(ours - theirs).abs().max():.2e} (plan scale {theirs.abs().mean():.2f}), "
          f"terminal error {(end - z[4:]).norm(dim=-1).mean():.4f} vs {up.last_direct_diagnostics['terminal_latent_error']:.4f}")
    c = torch.randn(1, 6, 5, 10, generator=g)
    cost = up.get_cost({k: v[:1, None].expand(1, 6, *v.shape[1:]) for k, v in info.items()}, c)[0]
    mine = (m.terminal(z[:1].expand(6, -1), c[0]) - z[4]).square().sum(-1)
    print(f"{name}: CEM cost max rel d {((cost - mine) / cost).abs().max():.2e}")
