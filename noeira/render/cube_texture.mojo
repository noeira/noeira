"""MuJoCo's builtin cube textures, as six faces of pixels.

    var faces = builtin_cube_faces(CUBE_BUILTIN_GRADIENT, 64, r1, g1, b1, r2, g2, b2)
    # 6 * 64 * 64 * 3 bytes: faces +x, -x, +y, -y, +z, -z, each row by row from its top

`mjCTexture::BuiltinCube` (`src/user/user_objects.cc`), transcribed. It is what
`<texture type="cube" builtin="gradient">` and `type="skybox"` hold in
`mjModel.tex_data`, and so what an image light shines with and what a sky is.

## The gradient is by ELEVATION, not by row

A side face is not a vertical ramp. Each texel is a direction, and the colour
is a function of that direction's elevation: `rgb1` towards +y (the cube's
up), `rgb2` towards -y, through `interp`'s own curve

    alpha = 0.5 * (1 + (p / sqrt(1 + p * p)) * sqrt(2)),  clamped to [0, 1]

with `p` the elevation over a quarter turn. The up face therefore has `rgb1`
at its centre and less of it towards its edges, and a side face's top row is
not pure `rgb1` (0.81 of it at the middle of the row for a 64-texel face).
A ramp over the rows gives a different environment, visibly so in a mirror.

## Channels

Bytes are `(byte)(255 * colour)`: TRUNCATED, as the C cast does.

Gated byte for byte against `mjModel.tex_data`
(`tests/physics3d/test_builtin_cube_vs_mujoco.mojo`).
"""

from std.math import acos, asin, sqrt

comptime CUBE_BUILTIN_GRADIENT: Int = 1
comptime CUBE_BUILTIN_FLAT: Int = 3
"""`flat_model.TEX_BUILTIN_*`'s numbering for the two patterns made here."""

comptime _HALF_PI: Float64 = 1.5707963267948966


def _interp(
    mut out: List[UInt8], at: Int,
    r1: Float64, g1: Float64, b1: Float64,
    r2: Float64, g2: Float64, b2: Float64, pos: Float64,
):
    """`user_objects.cc:interp`: three bytes at `out[at]`."""
    var alpha = 0.5 * (1.0 + pos / sqrt(1.0 + pos * pos) / (1.0 / sqrt(2.0)))
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    out[at + 0] = UInt8(Int(255.0 * (alpha * r1 + (1.0 - alpha) * r2)))
    out[at + 1] = UInt8(Int(255.0 * (alpha * g1 + (1.0 - alpha) * g2)))
    out[at + 2] = UInt8(Int(255.0 * (alpha * b1 + (1.0 - alpha) * b2)))


def builtin_cube_faces(
    builtin: Int, w: Int,
    r1: Float64, g1: Float64, b1: Float64,
    r2: Float64, g2: Float64, b2: Float64,
) raises -> List[UInt8]:
    """Six `w` x `w` RGB faces in MuJoCo's order: right, left, up, down, front, back.

    `gradient` and `flat` only. `checker` and the marks (`edge`, `cross`,
    `random`) are not made here and raise: an environment that silently lost
    its pattern is worse than none.
    """
    if w < 1:
        raise Error("builtin_cube_faces: a face needs at least one texel")
    var ww = w * w
    var out = List[UInt8](length=6 * ww * 3, fill=UInt8(0))
    if builtin == CUBE_BUILTIN_GRADIENT:
        for r in range(w):
            for c in range(w):
                # ⚠ A ONE-TEXEL FACE divides by zero in the reference (w - 1);
                # its centre direction is used here.
                var x = 2.0 * Float64(c) / Float64(w - 1) - 1.0 if w > 1 else 0.0
                var y = 1.0 - 2.0 * Float64(r) / Float64(w - 1) if w > 1 else 0.0
                var n = sqrt(1.0 + x * x + y * y)
                var elside = asin(y / n) / _HALF_PI
                var elup = 1.0 - acos(1.0 / n) / _HALF_PI
                var at = 3 * (r * w + c)
                _interp(out, 0 * 3 * ww + at, r1, g1, b1, r2, g2, b2, elside)
                _interp(out, 1 * 3 * ww + at, r1, g1, b1, r2, g2, b2, elside)
                _interp(out, 4 * 3 * ww + at, r1, g1, b1, r2, g2, b2, elside)
                _interp(out, 5 * 3 * ww + at, r1, g1, b1, r2, g2, b2, elside)
                _interp(out, 2 * 3 * ww + at, r1, g1, b1, r2, g2, b2, elup)
                _interp(out, 3 * 3 * ww + at, r1, g1, b1, r2, g2, b2, -elup)
    elif builtin == CUBE_BUILTIN_FLAT:
        # `rgb1` on the sides and up, `rgb2` on the down face.
        for f in range(6):
            var down = f == 3
            var rr = UInt8(Int(255.0 * (r2 if down else r1)))
            var gg = UInt8(Int(255.0 * (g2 if down else g1)))
            var bb = UInt8(Int(255.0 * (b2 if down else b1)))
            for i in range(ww):
                out[f * 3 * ww + 3 * i + 0] = rr
                out[f * 3 * ww + 3 * i + 1] = gg
                out[f * 3 * ww + 3 * i + 2] = bb
    else:
        raise Error(
            "builtin_cube_faces: builtin " + String(builtin) + " is not made"
            " here (gradient and flat are)"
        )
    return out^


comptime TEX_BUILTIN_GRADIENT: Int = 1
comptime TEX_BUILTIN_CHECKER: Int = 2
comptime TEX_BUILTIN_FLAT: Int = 3
comptime TEX_MARK_EDGE: Int = 1
comptime TEX_MARK_CROSS: Int = 2
comptime TEX_MARK_RANDOM: Int = 3


def _byte(v: Float64) -> UInt8:
    """`(std::byte)(255 * v)`: truncation, for a colour in [0, 1]."""
    var x = 255.0 * v
    if x < 0.0:
        x = 0.0
    if x > 255.0:
        x = 255.0
    return UInt8(Int(x))


def builtin_2d_pixels(
    builtin: Int, width: Int, height: Int,
    r1: Float64, g1: Float64, b1: Float64,
    r2: Float64, g2: Float64, b2: Float64,
    mark: Int = 0, mr: Float64 = 0.0, mg: Float64 = 0.0, mb: Float64 = 0.0,
) raises -> List[UInt8]:
    """`mjCTexture::Builtin2D`: a `<texture type="2d" builtin=...>` as RGB
    bytes, top row first, as MuJoCo holds it in `mjModel.tex_data`.

    `gradient` (radial, `rgb1` in the middle), `checker` (2 x 2: `rgb1` top
    left and bottom right) and `flat`; the `edge` and `cross` marks. The
    `random` mark draws from MuJoCo's own generator and is refused."""
    if width < 1 or height < 1:
        raise Error("builtin_2d_pixels: width and height must be at least 1")
    if mark == TEX_MARK_RANDOM:
        raise Error("builtin_2d_pixels: mark=\"random\" is not generated")
    var out = List[UInt8](length=width * height * 3, fill=UInt8(0))
    var c1 = [_byte(r1), _byte(g1), _byte(b1)]
    var c2 = [_byte(r2), _byte(g2), _byte(b2)]
    var cm = [_byte(mr), _byte(mg), _byte(mb)]
    if builtin == TEX_BUILTIN_GRADIENT:
        for r in range(height):
            for c in range(width):
                var x = 2.0 * Float64(c) / Float64(width - 1) - 1.0
                var y = 1.0 - 2.0 * Float64(r) / Float64(height - 1)
                var pos = 2.0 * sqrt(x * x + y * y) - 1.0
                # `interp(dst, rgb2, rgb1, pos)`: rgb2 is the one `alpha` weighs
                _interp(out, 3 * (r * width + c), r2, g2, b2, r1, g1, b1, pos)
    elif builtin == TEX_BUILTIN_CHECKER:
        for r in range(height):
            for c in range(width):
                var first = (r < height // 2) == (c < width // 2)
                for k in range(3):
                    out[3 * (r * width + c) + k] = c1[k] if first else c2[k]
    elif builtin == TEX_BUILTIN_FLAT:
        for i in range(width * height):
            for k in range(3):
                out[3 * i + k] = c1[k]
    else:
        raise Error("builtin_2d_pixels: builtin " + String(builtin) + " is not gradient, checker or flat")
    if mark == TEX_MARK_EDGE:
        for r in range(height):
            for k in range(3):
                out[3 * (r * width) + k] = cm[k]
                out[3 * (r * width + width - 1) + k] = cm[k]
        for c in range(width):
            for k in range(3):
                out[3 * c + k] = cm[k]
                out[3 * ((height - 1) * width + c) + k] = cm[k]
    elif mark == TEX_MARK_CROSS:
        for r in range(height):
            for k in range(3):
                out[3 * (r * width + width // 2) + k] = cm[k]
        for c in range(width):
            for k in range(3):
                out[3 * ((height // 2) * width + c) + k] = cm[k]
    return out^

