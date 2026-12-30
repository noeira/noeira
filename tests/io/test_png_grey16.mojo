"""Gate `encode_png_grey16` / `decode_png_grey16` in `noeira/io/png.mojo` against Pillow, both ways.

    pixi run build-http                                   # ONCE
    pixi run mojo run -I . tests/io/test_png_grey16.mojo

- what the encoder writes is opened by Pillow and held value by value (`tools/io/verify_png_grey16.py`);
- a file Pillow wrote, with at least three kinds of row filter in it, is read by the decoder and held value by
  value against the same formula.

A round trip through our own pair is in here too, and proves the least: the two were written together.
"""

from std.os import makedirs

from noeira.io.fileio import read_file_bytes
from noeira.io.png import (
    decode_png, decode_png_grey16, encode_png_grey16, load_png_grey16_file, save_png, save_png_grey16,
)
from noeira.io.proc import run_capture

comptime DIR = "/tmp/noeira_png_grey16"
comptime W = 23
comptime H = 17


def value(i: Int) -> Int:
    """As `value` in the verifier."""
    if i == 0: return 0
    if i == 1: return 65535
    if i == 2: return 255
    if i == 3: return 256
    return (i * 40503 + 12345) & 0xFFFF


def smooth(x: Int, y: Int) -> Int:
    """As `smooth` in the verifier."""
    return (x * 300 + y * 517 + ((x * y) % 7) * 1000 + (40000 if x > 11 else 0)) & 0xFFFF


def refuses_8bit_reader(ref bytes: List[UInt8]) -> Bool:
    try:
        _ = decode_png(bytes)
    except:
        return True
    return False


def refuses_16bit_reader(ref bytes: List[UInt8]) -> Bool:
    try:
        _ = decode_png_grey16(bytes)
    except:
        return True
    return False


def main() raises:
    print("=== io/png 16-bit grey ===")
    makedirs(String(DIR), exist_ok=True)

    var px = List[UInt16](length=W * H, fill=0)
    for i in range(W * H):
        px[i] = UInt16(value(i))
    var ours = String(DIR) + "/ours.png"
    save_png_grey16(ours, px, W, H)

    var back = load_png_grey16_file(ours)
    if back.width != W or back.height != H or len(back.pixels) != W * H:
        raise Error("round trip: read back " + String(back.width) + "x" + String(back.height))
    for i in range(W * H):
        if back.pixels[i] != px[i]:
            raise Error("round trip: value " + String(i) + " came back " + String(Int(back.pixels[i])))
    print("  round trip: " + String(W * H) + " values")

    var out = run_capture("python3 tools/io/verify_png_grey16.py " + String(DIR) + " 2>&1")
    if "PNG16-OK" not in out:
        raise Error("Pillow's verdict:\n" + out)
    print("  " + String(out.strip()))

    var theirs = load_png_grey16_file(String(DIR) + "/theirs.png")
    if theirs.width != W or theirs.height != H:
        raise Error("Pillow's file read as " + String(theirs.width) + "x" + String(theirs.height))
    var distinct_high = 0
    var seen = List[Bool](length=256, fill=False)
    for y in range(H):
        for x in range(W):
            var got = Int(theirs.pixels[y * W + x])
            if got != smooth(x, y):
                raise Error(
                    "Pillow's file: (" + String(x) + ", " + String(y) + ") read " + String(got) + ", it wrote "
                    + String(smooth(x, y))
                )
            if not seen[got >> 8]:
                seen[got >> 8] = True
                distinct_high += 1
    if distinct_high < 50:
        raise Error("vacuous: Pillow's file holds only " + String(distinct_high) + " distinct high bytes")
    print("  Pillow's file: " + String(W * H) + " values read, " + String(distinct_high) + " distinct high bytes")

    # each reader refuses the other's files
    var ours_bytes = read_file_bytes(ours)
    if not refuses_8bit_reader(ours_bytes):
        raise Error("decode_png returned an image for a 16-bit file")
    var grey8 = List[UInt8](length=W * H, fill=7)
    save_png(String(DIR) + "/grey8.png", grey8, W, H, 1)
    var grey8_bytes = read_file_bytes(String(DIR) + "/grey8.png")
    if not refuses_16bit_reader(grey8_bytes):
        raise Error("decode_png_grey16 returned an image for an 8-bit file")
    _ = decode_png(grey8_bytes)
    var short = List[UInt16](length=W * H - 1, fill=0)
    var raised = False
    try:
        _ = encode_png_grey16(short, W, H)
    except:
        raised = True
    if not raised:
        raise Error("encode_png_grey16 took " + String(W * H - 1) + " values for " + String(W) + "x" + String(H))
    print("  each reader refuses the other's file; a short buffer is refused")

    print("[PASS] io/png 16-bit grey")
