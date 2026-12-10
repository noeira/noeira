#!/usr/bin/env python3
# +--------------------------------------------------------------------------+ #
# | The 8 x 8 table behind the PBR mode's energy compensation
# +--------------------------------------------------------------------------+ #
"""Prints `pbr_e_table` and `pbr_fc_table`, pasted by hand into
`noeira/render/gpu_shaders.mojo` (`_PBR_MSL`) and its GLSL twins.

    pixi run python tools/render/pbr_spec_albedo_table.py

`E(NoV, perceptual roughness)` is the directional albedo of the GGX specular
lobe with Fresnel = 1: the `y` of Filament's DFG table. The shaders use it for
Filament's multiple-scattering compensation, `1 + f0 * (1 / E - 1)`, without
which a rough metal comes out dark (38 grey levels too dark at roughness 1 in
the sphere-grid comparison against MuJoCo 4.0.1's Filament renderer).

Computed as Filament computes it: importance sampling of the GGX normal
distribution with the height-correlated Smith visibility, 4096 Hammersley
samples. Rows are perceptual roughness 0..1, columns NoV 0..1, eight of each.
The NoV = 0 column is a limit, not a value anything is shaded with.

The second table is the same integral weighted by Schlick's `(1 - VoH)^5`
(Filament's `dfg.x`). The environment's specular reflectance is then
`mix(fc, e, f0)`, Filament's `specularDFG`.
"""

import math

import numpy as np

N = 8
SAMPLES = 4096


def spec_albedo(nov: float, perceptual: float, fresnel_part: bool = False) -> float:
    a = max(perceptual, 0.045) ** 2
    i = np.arange(SAMPLES)
    u1 = (i + 0.5) / SAMPLES
    u2 = np.zeros(SAMPLES)
    bits = i.astype(np.uint32).copy()
    f = 0.5
    for _ in range(32):  # radical inverse, base 2
        u2 += f * (bits & 1)
        bits >>= 1
        f *= 0.5
    phi = 2 * math.pi * u1
    cos_h = np.sqrt((1 - u2) / (1 + (a * a - 1) * u2))
    sin_h = np.sqrt(1 - cos_h**2)
    h = np.stack([sin_h * np.cos(phi), sin_h * np.sin(phi), cos_h], 1)
    nov = max(nov, 1e-3)
    v = np.array([math.sqrt(1 - nov * nov), 0, nov])
    voh = h @ v
    l = 2 * voh[:, None] * h - v
    nol = np.clip(l[:, 2], 0, 1)
    noh = np.clip(h[:, 2], 1e-6, 1)
    a2 = a * a
    vis = 0.5 / np.maximum(
        nol * np.sqrt(nov * nov * (1 - a2) + a2) + nov * np.sqrt(nol * nol * (1 - a2) + a2), 1e-7
    )
    gv = np.where(nol > 0, 4 * vis * np.clip(voh, 0, 1) * nol / noh, 0.0)
    if fresnel_part:
        # the x of Filament's table: the same integral weighted by Schlick's
        # (1 - VoH)^5, i.e. what the lobe reflects at f0 = 0
        return float((gv * (1 - np.clip(voh, 0, 1)) ** 5).mean())
    return float(gv.mean())


def main():
    print("// pbr_e_table: the lobe's albedo at F = 1 (Filament's dfg.y)")
    for i in range(N):
        row = [spec_albedo(j / (N - 1), i / (N - 1)) for j in range(N)]
        print("    " + ", ".join(f"{x:.4f}" for x in row) + ",")
    print("// pbr_fc_table: its Fresnel-weighted part (Filament's dfg.x)")
    for i in range(N):
        row = [spec_albedo(j / (N - 1), i / (N - 1), fresnel_part=True) for j in range(N)]
        print("    " + ", ".join(f"{x:.4f}" for x in row) + ",")


if __name__ == "__main__":
    main()
