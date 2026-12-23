"""optax's optimizer steps, as numbers: what `tests/nn/test_optax_steps.mojo`
holds `Adam.nesterov` and `Muon.debias` against.

    <venv>/bin/python tools/nablapo/dump_optimizer_reference.py

The original NablaPO builds the policy's optimizer from optax
(`core/optim/muon.py`: `optax.contrib.muon`, Adam with Nesterov momentum on
what is not Muon's). NOTHING IS WRITTEN AGAIN HERE: one [6, 4] matrix, four
gradients, and where optax (in float64) leaves the matrix after each step of

  ADAM    optax.adam(lr, b1=0.9, b2=0.95, eps=1e-8)
  NADAM   the same with nesterov=True
  MUON    optax.contrib.muon(lr, beta=0.95, consistent_rms=0.1)

Prints the tables of the test.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import optax

IN, OUT, LR = 6, 4, 0.01


def run(opt, w0, grads):
    p = {"w": jnp.asarray(w0)}
    st = opt.init(p)
    out = []
    for g in grads:
        u, st = opt.update({"w": jnp.asarray(g)}, st, p)
        p = optax.apply_updates(p, u)
        out.append(np.asarray(p["w"]))
    return out


def row(name, x):
    print(f"    var {name}: List[Float64] = [")
    flat = np.asarray(x).reshape(-1)  # [IN, OUT] row-major
    for i in range(0, flat.size, 4):
        print("        " + " ".join(f"{v:.12g}," for v in flat[i:i + 4]))
    print("    ]")


def main():
    rng = np.random.default_rng(7)
    w0 = rng.normal(size=(IN, OUT)) * 0.5
    grads = [rng.normal(size=(IN, OUT)) * s for s in (1.0, 0.3, 2.0, 0.7)]
    row("w0", w0)
    for k, g in enumerate(grads):
        row(f"g{k + 1}", g)
    for name, opt in (
        ("adam", optax.adam(LR, b1=0.9, b2=0.95, eps=1e-8)),
        ("nadam", optax.adam(LR, b1=0.9, b2=0.95, eps=1e-8, nesterov=True)),
        ("muon", optax.contrib.muon(LR, beta=0.95, consistent_rms=0.1)),
    ):
        for k, w in enumerate(run(opt, w0, grads)):
            row(f"{name}{k + 1}", w)


if __name__ == "__main__":
    main()
