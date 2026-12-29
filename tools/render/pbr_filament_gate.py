#!/usr/bin/env python3
"""The physically based window against MuJoCo 4's Filament renderer, picture for picture.

    pixi run mojo build -I . -o build/render_shot examples/physics3d/render_shot.mojo
    pixi run python tools/render/pbr_filament_gate.py [--keep DIR] [--only NAME]

For each scene of `tests/render/pbr_filament/`, one picture from
`build/render_shot --pbr` and one from MuJoCo 4.2.0's Filament renderer, same
camera, 1280 x 720, and two numbers:

    mean   the mean absolute difference over the picture, in levels of 255
    band   the largest SIGNED mean difference over a band of 90 rows. A band
           is where a missing feature shows (a floor without its mirror, a
           horizon in the wrong place) when the whole-picture mean hides it
           behind texture noise.
    p99    the 99th percentile of the per-pixel difference (its largest
           channel). A feature that covers a hundredth of the picture, a
           missing shadow, moves neither of the other two.

Each scene has a ceiling for the three (`CASES`): what was measured when the
feature was accepted (28 Nov 2026 for MuJoCo 4.0.1, 29 Dec 2026 for what 4.2
added or moved; Metal) plus 0.6, 0.8 and 4 levels, room
for the two renderers' different anti-aliasing and no more. A scene over its ceiling fails the run (exit 1).

The Filament renderer is the pinned MuJoCo's own (4.2.0, from PyPI, with its
`mujoco_studio` part). `NOEIRA_MUJOCO4_DIR` names another install to put in
front of it (it was needed while the environment pinned 3.12). Without a
Filament-capable MuJoCo, or without `build/render_shot`, the gate says so and
exits 2: it has not passed.

Most scenes turn the ambient occlusion off (`filament.ao.enabled`, which both
renderers read), so that each shows one feature; the `ao_*` scenes leave it
on, as MuJoCo has it by default.

A window opens for each of our pictures: this is not a headless gate.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCENES = os.path.join(ROOT, "tests", "render", "pbr_filament")
SHOT = os.path.join(ROOT, "build", "render_shot")
W, H = 1280, 720

GRID = (0.0, -5.0, 3.2, 0.0, 0.0, 0.3)
EYE = (-1.2, -3.2, 1.25, 0.6, 1.5, 0.8)
ABOVE = (0.5, -2.5, 3.5, 0.0, 0.0, 0.0)

# scene, camera (eye, target), ceilings: mean, band, p99
CASES = [
    ("grid", GRID, 1.1, 1.2, 12.0),                 # a sun; metallic-roughness and classic materials
    ("grid_spot", GRID, 1.0, 1.1, 9.0),            # a coloured spot: cone, range
    ("grid_env", GRID, 1.3, 1.4, 11.0),             # the environment light alone
    ("grid_sun_env", GRID, 1.5, 1.5, 12.0),
    ("grid_shadow", GRID, 1.5, 1.5, 12.0),          # the sun's shadow
    ("grid_point3", GRID, 1.6, 2.3, 11.0),          # a point light
    ("grid_emis", GRID, 1.1, 1.2, 10.0),            # emission
    ("sky", EYE, 1.4, 1.4, 8.0),                   # the sky behind a ball
    ("s_fin", ABOVE, 1.1, 1.4, 10.0),               # a finite plane's texture mapping
    ("s_inf", ABOVE, 2.9, 1.9, 19.0),               # an infinite plane's (Filament does not filter it far away)
    ("c_checker", ABOVE, 1.7, 1.0, 12.0),           # a builtin checker
    ("c_inf_uni", ABOVE, 2.3, 2.0, 13.0),
    ("plane_no_sky", EYE, 1.3, 1.2, 7.0),          # the 200 m square, black behind
    ("horizon", EYE, 1.5, 1.4, 8.0),               # the horizon disk and its haze
    ("mirror_box", EYE, 1.5, 1.5, 8.0),            # a reflective box under a sky
    ("mirror_plane_horizon", EYE, 1.5, 1.4, 7.0),  # a reflective plane out to the horizon
    ("shadow_two_spots", GRID, 1.4, 1.2, 10.0),     # two spots that both cast
    ("shadow_sun_two_spots", GRID, 1.4, 1.4, 13.0), # a sun and two spots: three shadow maps
    # the fallback mode: no light of the model has an intensity
    ("fallback_env", GRID, 1.6, 1.8, 10.0),         # the bundled environment alone (no light, no headlight)
    ("fallback_headlight", GRID, 1.3, 1.9, 10.0),   # and the viewer's headlight
    ("fallback_light", GRID, 1.5, 1.6, 10.0),       # and one light, which casts
    # ambient occlusion ON, as MuJoCo has it by default
    ("ao_grid_env", GRID, 1.4, 2.0, 13.0),          # the environment light alone: the occlusion's whole effect
    ("ao_grid_sun_env", GRID, 1.4, 1.4, 13.0),
    ("ao_mirror_box", EYE, 1.5, 1.5, 8.0),
    # MuJoCo 4.2
    ("mirror_thick", EYE, 1.5, 1.5, 12.0),          # reflects in its front face; what crosses it is clipped there
    ("headlight_on", EYE, 1.3, 1.2, 8.0),          # `active="true"`: beside a physical light too, and white
    ("headlight_auto", EYE, 1.3, 1.2, 8.0),        # the default: not beside a physical light
    ("cube_tex", EYE, 1.5, 1.5, 12.0),             # a cube texture, per object and `texuniform`
]

FILAMENT = r'''
import sys, math
import numpy as np, mujoco
from PIL import Image
from mujoco import mjrf
from mujoco.rendering.filament import model_scene, renderer as frenderer
scene, out = sys.argv[1:3]
eye = np.array([float(x) for x in sys.argv[3:6]]); tgt = np.array([float(x) for x in sys.argv[6:9]])
W, H = int(sys.argv[9]), int(sys.argv[10])
m = mujoco.MjModel.from_xml_path(scene); m.vis.global_.offwidth, m.vis.global_.offheight = W, H
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
v = tgt - eye; dist = np.linalg.norm(v)
cam.lookat[:] = tgt; cam.distance = dist
cam.azimuth = math.degrees(math.atan2(v[1], v[0])); cam.elevation = math.degrees(math.asin(v[2] / dist))
ctx = mjrf.Context(mjrf.ContextConfig()); fr = frenderer.Renderer(ctx)
ms = model_scene.ModelScene(ctx, m, fr.scene("s")); buf = np.empty((H, W, 3), dtype=np.uint8); fr.target("s", buf)
ms.update(d)
# (the headlight comes from the model since 4.2, `mjrf_modelRenderOpts`: the view's own is not read)
fr.render([frenderer.View(scene="s", target="s", camera=mujoco.mjv_camera2GLCamera(m, d, cam))])
Image.fromarray(buf.copy()).save(out)
print('MJVERSION', mujoco.__version__)
'''


def not_run(why):
    print("pbr_filament_gate: NOT RUN.", why)
    sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", help="keep the pictures (ours, Filament, side by side) in this folder")
    ap.add_argument("--only", help="one scene by name")
    args = ap.parse_args()

    mj4 = os.environ.get("NOEIRA_MUJOCO4_DIR", "")
    if mj4 and not os.path.isdir(os.path.join(mj4, "mujoco")):
        not_run(f"NOEIRA_MUJOCO4_DIR is set and there is no MuJoCo at {mj4}.")
    probe = dict(os.environ)
    if mj4:
        probe["PYTHONPATH"] = mj4 + os.pathsep + probe.get("PYTHONPATH", "")
    if subprocess.run([sys.executable, "-c", "from mujoco.rendering.filament import renderer"],
                      env=probe, capture_output=True).returncode != 0:
        not_run("This Python's MuJoCo has no Filament renderer (the environment pins mujoco==4.2.0 from PyPI: `pixi install`).")
    if not os.path.exists(SHOT):
        not_run("build/render_shot is missing: pixi run mojo build -I . -o build/render_shot examples/physics3d/render_shot.mojo")

    work = tempfile.mkdtemp(prefix="pbr_gate_")
    if args.keep:
        os.makedirs(args.keep, exist_ok=True)
    env4 = probe
    failed, version = [], "?"
    print(f"{'scene':22s} {'mean':>6s} {'ceil':>5s}   {'band':>6s} {'ceil':>5s}   {'p99':>5s} {'ceil':>5s}")
    for name, cam, mean_max, band_max, p99_max in CASES:
        if args.only and name != args.only:
            continue
        scene = os.path.join(SCENES, name + ".xml")
        cam_s = [f"{x:g}" for x in cam]
        # ours: `render_shot` writes screenshot_0.jpg into its working directory
        cwd = os.path.join(work, name)
        os.makedirs(cwd)
        r = subprocess.run([SHOT, scene, "--cam-free", *cam_s, "--size", str(W), str(H), "--pbr"],
                           cwd=cwd, capture_output=True, text=True)
        ours_p = os.path.join(cwd, "screenshot_0.jpg")
        if not os.path.exists(ours_p):
            print(f"{name:22s} render_shot wrote no picture:\n{(r.stdout + r.stderr)[-600:]}")
            failed.append(name)
            continue
        fil_p = os.path.join(cwd, "filament.png")
        f = subprocess.run([sys.executable, "-c", FILAMENT, scene, fil_p, *cam_s, str(W), str(H)],
                           env=env4, capture_output=True, text=True)
        if not os.path.exists(fil_p):
            print(f"{name:22s} Filament wrote no picture:\n{(f.stdout + f.stderr)[-600:]}")
            failed.append(name)
            continue
        for line in f.stdout.splitlines():
            if line.startswith("MJVERSION "):
                version = line.split()[1]
        a = np.asarray(Image.open(ours_p).convert("RGB")).astype(float)
        b = np.asarray(Image.open(fil_p).convert("RGB")).astype(float)
        if a.shape != b.shape:
            print(f"{name:22s} sizes differ: ours {a.shape}, Filament {b.shape}")
            failed.append(name)
            continue
        mean = float(np.abs(a - b).mean())
        signed = (a - b).mean(2)
        band = max((abs(float(signed[r0:r0 + 90].mean())) for r0 in range(0, H, 90)))
        p99 = float(np.percentile(np.abs(a - b).max(2), 99))
        ok = mean <= mean_max and band <= band_max and p99 <= p99_max
        print(f"{name:22s} {mean:6.2f} {mean_max:5.1f}   {band:6.2f} {band_max:5.1f}   {p99:5.1f} {p99_max:5.1f}   {'ok' if ok else 'FAIL'}")
        if not ok:
            failed.append(name)
        if args.keep:
            shutil.copy(ours_p, os.path.join(args.keep, name + "_ours.jpg"))
            shutil.copy(fil_p, os.path.join(args.keep, name + "_filament.png"))
            Image.fromarray(np.concatenate([a, b], 1).astype(np.uint8)).save(os.path.join(args.keep, name + "_pair.jpg"), quality=90)
    shutil.rmtree(work, ignore_errors=True)
    print(f"against MuJoCo {version} (Filament)")
    if failed:
        print("FAILED:", " ".join(failed))
        sys.exit(1)
    print("all within their ceilings")


if __name__ == "__main__":
    main()
