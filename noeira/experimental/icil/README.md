# `experimental/icil/` — in-context imitation on the SO-101 (closed)

**Status: closed, 1 Dec 2026; may be reopened.** The question was whether a
policy trained only in noeira's simulator could do a new tabletop task on the
SO-101 from ONE demonstration, with no weight update, as SynthICL does
(CoRL 2026, arXiv 2606.08154; reference code Apache-2.0). It could not on this
budget. The released PyTorch model, trained on our pseudo-demonstrations,
fits its training frames to 4 mm but does not succeed in closed loop, even on
the scenes it was trained on.

## The steps

| step | what | where |
|---|---|---|
| E0 | one scripted demonstration replayed on re-drawn scenes, no learning: the ceiling of the scripted expert | `examples/so101/tower_demo_replay.mojo` |
| P1a | pseudo-tasks: object-relative waypoints (onto, beside, displace, drag, random), a kinematic rollout and the same rollout in physics | `pseudo_task.mojo`, `tower_kin.mojo` |
| P1b | the pair test: do a pair's two trajectories agree in object frames, and hold in physics | `examples/so101/icil_pairs_check.mojo` |
| P1c | the prop pool scene and the generator: rendered, masked pairs in the reference trainer's layout | `pool.mojo`, `h5_episode.mojo`, `examples/so101/icil_generate.mojo`, `noeira/tasks/{families,scenes,tasks,placement}/so101_icil*`, `noeira/tasks/assets/props/icil_*.xml` |
| P2 | the reference model trained on that store, and its context gate (a matched demonstration against another task's on the same props) | `tools/icil/train_reference.py`, `tools/icil/offline_error.py` |
| — | closed loop in the sim with the PyTorch model, before any port | `examples/so101/icil_sim_server.mojo`, `tools/icil/closed_loop.py` |
| P3 | a Mojo inference port | not started |

`tools/icil/` drives a checkout of the reference
(github.com/sNiper-Qian/synthicl) and loads DINOv2 or DINOv3 (Meta's DINOv3
licence; the weights are not in the tree).

## What was measured

* **A 10,000-pair store, 16 epochs (P2):** the context gate fails: the model does not use the demonstration. The paper trains for 2,000 epochs on up to 3 M trajectories; on one RTX 5090 (1.8 steps/s) that schedule takes days to weeks.
* **48 pairs, 12,000 steps (250 epochs), the memorisation check:** first-action error 3.9 mm on training frames (a label step is 17.5 mm); carrying the prop, 3.6 mm with the demonstration and 17.7 mm with a blank one. The model takes the destination from the demonstration.
* **Closed loop on those same 48 scenes:** 12.5 % with 4 actions per query, 2 % with 1. The jaw closes on the task's prop 98 % of the time, but the gripper is about 15 mm off, in height and sideways; this gripper on 20 to 25 mm props tolerates about 5 mm. Closes that happen to be within 5 mm lift the prop 80 % of the time, so the sim and the grasp are sound.
* **Waypoint noise as in the reference's generator** (`--wp-noise`: ±5 mm per axis, 0.04 rad, per trajectory): shorter tail offline, closed loop 4 %.
* **Oracle jaw** (`closed_loop.py --oracle-jaw`): closes at the right height, still about 14 mm off sideways; 6 to 10 %.
* **Oracle grasp** (`closed_loop.py --oracle-grasp`: the sim grasps at the policy's first close; 92 % on the replayed labels): the policy then places 26 to 42 mm from the target (tolerance 25 mm); 15 to 30 %.
* **DINOv3 ViT-S/16+ against DINOv2 ViT-S/14**, 3,000 steps: 12.9 against 15.1 mm, one run each.

## Why it closed

The model reliably picks which object to act on. Where it takes the gripper,
to grasp and to place, is 3 to 6 times too coarse for this arm, even on its
own 96 training trajectories. The paper's remedy is scale (millions of
trajectories, a 7-joint arm, more forgiving objects), which this budget does
not reach. A hybrid with a perception-guided grasp would leave the model only
the choice of object.

## Reopening it

The generator, the server and the trainer wrapper run as they are; the
command lines are in each file's docstring. Worth trying first: a much larger
store at the paper's schedule, if compute allows, or a gripper and prop set
with more tolerance.
