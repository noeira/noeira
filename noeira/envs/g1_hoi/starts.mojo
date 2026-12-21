"""The clip's frames that an episode may start at.

After `contact_start_frames` of NablaPO's `tasks/hoi/env.py`
(github.com/sailab-ai/NablaPO at e5ff5c1, Apache-2.0).

A frame is CLEAR when nothing of the reference is nearer the box than
`RESET_MIN_DIST` (`HoiTables.clear_start`): 261 of this clip's 657, all before
the hands reach the box. An episode that can only start there has to carry the
box for eight seconds before it sees the end of the clip. So frames with the
robot ON the box are taken too, when two things hold:

  * the reference is not deeper in the box than `tol` (a retargeted hand is a
    few centimetres inside the box it holds: 1.2 to 3.0 cm on this clip);
  * the physics takes the frame: `substeps` steps from the reference state,
    the servos at the clip's next frame and the box held where the clip has
    it, leave the robot no deeper in the box than `max_penetration` and no
    velocity of the robot more than `max_speed` from where it began.

The start state is the reference's either way. Neither of the clip's last two
frames is one.

On the host, one world, the engine in float64 with the model's own solver
settings: it is run once, before training. The original's counts on this clip,
with its own engine: 261 clear, 263 with 5 mm for both bounds, 545 with 3 cm
(its demo's). `tests/envs/test_g1_hoi_starts.mojo` holds ours against them.
"""

from std.math import abs

from max.gpu.host import DeviceContext

from noeira.envs.g1_joystick.task import JOY_NU, TAB_EFFORT, TAB_KD, TAB_KP
from noeira.envs.robots.unitree_g1_mjlab_hoi_xml import (
    G1H_BOX_BODY, G1H_BOX_QPOS, G1H_BOX_QVEL, UnitreeG1MjlabHoiModel,
)
from noeira.nn.core.ptr import mptr
from noeira.physics3d.adjoint.actuation import pd_torque
from noeira.physics3d.fields import Data, Model
from noeira.physics3d.gpu.constants import (
    CONTACT_IDX_BODY_A, CONTACT_IDX_BODY_B, CONTACT_IDX_DIST, CONTACT_SIZE,
    META_IDX_NUM_CONTACTS,
)
from noeira.physics3d.integrator.euler import EulerIntegrator
from noeira.physics3d.model.model_dims import ModelDims

from .clip import HoiClip
from .task import (
    F_QPOS, F_QVEL, F_REC, HOI_NQ, HOI_NV, HoiTables, hoi_base, hoi_ctrl,
    hoi_tables,
)

comptime _M = UnitreeG1MjlabHoiModel
comptime _MD = ModelDims[_M]
comptime _HT = DType.float64


struct HoiStarts(Movable):
    """The frames, in the clip's order, and what the check saw of each frame
    that had the robot on the box (`asked`, with its `depth` in the box and
    its `speed` after the steps; -1 where the state was not a number)."""

    var frames: List[Int]
    var clear: Int
    var asked: List[Int]
    var depth: List[Float64]
    var speed: List[Float64]
    var taken: List[Bool]

    def __init__(out self):
        self.frames = List[Int]()
        self.clear = 0
        self.asked = List[Int]()
        self.depth = List[Float64]()
        self.speed = List[Float64]()
        self.taken = List[Bool]()

    def settled(self) -> Int:
        return len(self.frames) - self.clear


def _number(x: Float64) -> Bool:
    return x == x and abs(x) < 1e30


def hoi_start_frames(
    ctx: DeviceContext[], clip: HoiClip, tol: Float64 = 0.005,
    substeps: Int = 4, max_penetration: Float64 = 0.005,
    max_speed: Float64 = 2.0, contact: Bool = True,
) raises -> HoiStarts:
    """`contact=False`: the clear frames only. The bounds are the original's
    defaults; its demo of the box has 0.03 for `tol` and `max_penetration`."""
    var m = Model[_HT, _MD]()
    _M.init_fields[_HT](ctx, m)
    var d = Data[_HT, _MD, 1]()
    var integ = EulerIntegrator[
        _HT, _MD, _M.CONE_TYPE, 1, "newton", MAX_CONDIM=_M.MAX_CONDIM
    ]()
    var tabs = hoi_tables(m, clip)
    var tab = mptr(tabs.tab)
    var frames = mptr(tabs.frames)
    var out = HoiStarts()
    var target = List[Float64](length=JOY_NU, fill=0)

    for f in range(tabs.n):
        if tabs.clear_start(f):
            out.frames.append(f)
            out.clear += 1
            continue
        if not contact or f >= tabs.n - 2 or tabs.nearest[f] < -tol:
            continue

        var rec = frames.unsafe_offset(f * F_REC)
        for i in range(HOI_NQ):
            d.qpos.data[i] = rec[unsafe_offset=F_QPOS + i]
        for i in range(HOI_NV):
            d.qvel.data[i] = rec[unsafe_offset=F_QVEL + i]
            d.qacc_warmstart.data[i] = 0
        for j in range(JOY_NU):
            target[j] = hoi_ctrl(tab, j, hoi_base(tab, frames, f, j), 0.0)
        for _ in range(substeps):
            for i in range(HOI_NV):
                d.qfrc.data[i] = 0
            for j in range(JOY_NU):
                d.qfrc.data[6 + j] = pd_torque(
                    tabs.tab[TAB_KP + j], tabs.tab[TAB_KD + j],
                    tabs.tab[TAB_EFFORT + j], target[j], d.qpos.data[7 + j],
                    d.qvel.data[6 + j],
                )
            integ.step["cpu"](d, m)
            # the box is held where the clip has it
            for i in range(7):
                d.qpos.data[G1H_BOX_QPOS + i] = rec[
                    unsafe_offset=F_QPOS + G1H_BOX_QPOS + i
                ]
            for i in range(6):
                d.qvel.data[G1H_BOX_QVEL + i] = rec[
                    unsafe_offset=F_QVEL + G1H_BOX_QVEL + i
                ]

        var fine = True
        for i in range(HOI_NQ):
            fine = fine and _number(d.qpos.data[i])
        for i in range(HOI_NV):
            fine = fine and _number(d.qvel.data[i])
        var depth = 0.0
        var speed = 0.0
        if fine:
            # the last step's contacts of the robot with the box
            var n = min(
                Int(d.meta.data[META_IDX_NUM_CONTACTS]), _MD.MAX_CONTACTS
            )
            for c in range(n):
                var o = c * CONTACT_SIZE
                var a = Int(d.contacts.data[o + CONTACT_IDX_BODY_A])
                var b = Int(d.contacts.data[o + CONTACT_IDX_BODY_B])
                if a != G1H_BOX_BODY and b != G1H_BOX_BODY:
                    continue
                if a + b - G1H_BOX_BODY < 1:  # the floor
                    continue
                depth = max(depth, -d.contacts.data[o + CONTACT_IDX_DIST])
            for i in range(G1H_BOX_QVEL):
                speed = max(
                    speed, abs(d.qvel.data[i] - rec[unsafe_offset=F_QVEL + i])
                )
        else:
            depth = -1
            speed = -1
        var ok = fine and depth <= max_penetration and speed <= max_speed
        out.asked.append(f)
        out.depth.append(depth)
        out.speed.append(speed)
        out.taken.append(ok)
        if ok:
            out.frames.append(f)
    if len(out.frames) == 0:
        raise Error("hoi_start_frames: the clip has no frame to start from")
    return out^
