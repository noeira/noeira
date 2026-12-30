"""A clip of OmniRetarget's robot-object set, at the control rate.

After NablaPO's `tasks/hoi/motion.py` (github.com/sailab-ai/NablaPO at e5ff5c1,
Apache-2.0). The data are OmniRetarget's (Hugging Face dataset
`omniretarget/OmniRetarget_Dataset`, `robot-object.zip`, MIT licence; the
motions are retargeted from OMOMO); the user downloads them. A clip is an
`.npz`, which is a zip of `.npy` files: unpack it first,

    unzip -o sub12_largebox_036_original.npz -d <dir>

and give `<dir>` to `load_hoi_clip`. It holds `fps` and `qpos` [T, 43]: the
robot's base (qw qx qy qz x y z), the G1's 29 joints in the order of the
model's motors, the object (qw qx qy qz x y z).

What comes out is MuJoCo's layout at 50 Hz: `qpos` [F, 43] = base (x y z, qw qx
qy qz), joints, object (x y z, qw qx qy qz); `qvel` [F, 41] by central
differences (a free body's linear velocity in the world, its angular velocity
in its own axes). Positions are interpolated linearly, quaternions too and then
normalised, their signs made continuous first. The numbers are rounded to
float32, as the original keeps them: the reference tables are made from these.
"""

from std.math import atan2, sqrt

from noeira.io.npy import load_npy_2d_f64, load_npy_f64

comptime CLIP_NQ: Int = 43
comptime CLIP_NV: Int = 41
comptime CLIP_DT: Float64 = 0.02
comptime _ROOT_QUAT: Int = 3
comptime _BOX_QUAT: Int = 39


struct HoiClip(Movable):
    var frames: Int
    var qpos: List[Float64]  # [frames, 43]
    var qvel: List[Float64]  # [frames, 41]

    def __init__(out self, frames: Int, var qpos: List[Float64], var qvel: List[Float64]):
        self.frames = frames
        self.qpos = qpos^
        self.qvel = qvel^


def _to_mujoco(raw: List[Float64], rows: Int) -> List[Float64]:
    """OmniRetarget's columns in MuJoCo's order."""
    var q = List[Float64](length=rows * CLIP_NQ, fill=0.0)
    for i in range(rows):
        var s = i * CLIP_NQ
        for k in range(3):
            q[s + k] = raw[s + 4 + k]
            q[s + 36 + k] = raw[s + 40 + k]
        for k in range(4):
            q[s + 3 + k] = raw[s + k]
            q[s + 39 + k] = raw[s + 36 + k]
        for k in range(29):
            q[s + 7 + k] = raw[s + 7 + k]
    return q^


def _rotation_between(q: List[Float64], a: Int, b: Int) -> List[Float64]:
    """The rotation vector of conj(q[a..]) q[b..], in the axes of the first."""
    var w1 = q[a]
    var x1 = -q[a + 1]
    var y1 = -q[a + 2]
    var z1 = -q[a + 3]
    var w2 = q[b]
    var x2 = q[b + 1]
    var y2 = q[b + 2]
    var z2 = q[b + 3]
    var w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    var x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    var y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    var z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    var sign: Float64 = 1.0 if w + 1e-12 > 0.0 else -1.0
    w *= sign
    x *= sign
    y *= sign
    z *= sign
    var s = sqrt(x * x + y * y + z * z)
    if s > 1e-9:
        var k = 2.0 * atan2(s, w) / s
        return [x * k, y * k, z * k]
    return [2.0 * x, 2.0 * y, 2.0 * z]


def hoi_clip(raw: List[Float64], fps: Float64) raises -> HoiClip:
    """`raw` [T, 43] as the file has it, at `fps` frames a second."""
    if len(raw) % CLIP_NQ != 0 or len(raw) < 2 * CLIP_NQ:
        raise Error("hoi_clip: not rows of 43")
    var rows = len(raw) // CLIP_NQ
    var q = _to_mujoco(raw, rows)
    # a quaternion and its opposite are one rotation: keep each on the side
    # of the one before, or the interpolation goes the long way round
    for i in range(1, rows):
        for a in [_ROOT_QUAT, _BOX_QUAT]:
            var s = i * CLIP_NQ + a
            var dot = Float64(0)
            for k in range(4):
                dot += q[s + k] * q[s - CLIP_NQ + k]
            if dot < 0.0:
                for k in range(4):
                    q[s + k] = -q[s + k]
    var end = Float64(rows - 1) / fps
    var n = 0
    while Float64(n) * CLIP_DT < end + 1e-9:
        n += 1
    var out = List[Float64](length=n * CLIP_NQ, fill=0.0)
    for i in range(n):
        var t = Float64(i) * CLIP_DT
        var j = Int(t * fps)
        if j > rows - 2:
            j = rows - 2
        # the frame at or before t, whatever the rounding of t * fps
        while j > 0 and Float64(j) / fps > t:
            j -= 1
        while j < rows - 2 and Float64(j + 1) / fps <= t:
            j += 1
        var t0 = Float64(j) / fps
        var t1 = Float64(j + 1) / fps
        for k in range(CLIP_NQ):
            var a = q[j * CLIP_NQ + k]
            var b = q[(j + 1) * CLIP_NQ + k]
            out[i * CLIP_NQ + k] = (b - a) / (t1 - t0) * (t - t0) + a
        if t >= end:
            for k in range(CLIP_NQ):
                out[i * CLIP_NQ + k] = q[(rows - 1) * CLIP_NQ + k]
        for a in [_ROOT_QUAT, _BOX_QUAT]:
            var s = i * CLIP_NQ + a
            var norm = sqrt(
                out[s] * out[s] + out[s + 1] * out[s + 1]
                + out[s + 2] * out[s + 2] + out[s + 3] * out[s + 3]
            )
            for k in range(4):
                out[s + k] /= norm
    var v = List[Float64](length=n * CLIP_NV, fill=0.0)
    for i in range(n):
        var i0 = i - 1 if i > 0 else 0
        var i1 = i + 1 if i < n - 1 else n - 1
        var h = Float64(i1 - i0) * CLIP_DT
        var a = i0 * CLIP_NQ
        var b = i1 * CLIP_NQ
        var s = i * CLIP_NV
        for k in range(3):
            v[s + k] = (out[b + k] - out[a + k]) / h
            v[s + 35 + k] = (out[b + 36 + k] - out[a + 36 + k]) / h
        for k in range(29):
            v[s + 6 + k] = (out[b + 7 + k] - out[a + 7 + k]) / h
        var root = _rotation_between(out, a + _ROOT_QUAT, b + _ROOT_QUAT)
        var box = _rotation_between(out, a + _BOX_QUAT, b + _BOX_QUAT)
        for k in range(3):
            v[s + 3 + k] = root[k] / h
            v[s + 38 + k] = box[k] / h
    for i in range(len(out)):
        out[i] = Float64(Float32(out[i]))
    for i in range(len(v)):
        v[i] = Float64(Float32(v[i]))
    return HoiClip(n, out^, v^)


def load_hoi_clip(dir: String) raises -> HoiClip:
    """From an unpacked clip: `<dir>/qpos.npy` and `<dir>/fps.npy`."""
    var raw = load_npy_2d_f64(dir + "/qpos.npy", CLIP_NQ)
    var fps = load_npy_f64(dir + "/fps.npy")
    if len(fps) != 1 or fps[0] <= 0.0:
        raise Error("load_hoi_clip: '" + dir + "/fps.npy' is not one rate")
    return hoi_clip(raw.values, fps[0])
