"""The third opinion for `noeira/io/png`'s 16-bit grey pair, with Pillow.

    python3 tools/io/verify_png_grey16.py <dir>

`tests/io/test_png_grey16.mojo` writes `<dir>/ours.png` and calls this. It

1. opens `ours.png` in Pillow and holds every value against the generator the test used
   (`value(i)` below, repeated there);
2. writes `<dir>/theirs.png` with Pillow, which filters each row as it sees fit, for the test to read back with
   the Mojo decoder. A fixture whose rows all carry filter 0 would test nothing of the decoder's four other
   filters at two bytes a pixel, so this fails unless at least three kinds of filter are in the file.

Prints `PNG16-OK` and exits 0 only when both hold.
"""

import os
import struct
import sys
import zlib

import numpy as np
from PIL import Image

W, H = 23, 17


def value(i):
    """What the test writes at pixel i: both ends, both bytes, and values that differ only in one byte."""
    if i == 0:
        return 0
    if i == 1:
        return 65535
    if i == 2:
        return 255
    if i == 3:
        return 256
    return (i * 40503 + 12345) & 0xFFFF


def smooth(x, y):
    """What Pillow writes: slopes with steps, so that row filters pay."""
    return (x * 300 + y * 517 + ((x * y) % 7) * 1000 + (40000 if x > 11 else 0)) & 0xFFFF


def row_filters(path):
    data = open(path, "rb").read()
    pos, idat, depth, colour = 8, b"", None, None
    while pos < len(data):
        n, tag = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if tag == b"IHDR":
            depth, colour = body[8], body[9]
        if tag == b"IDAT":
            idat += body
        pos += 12 + n
    raw = zlib.decompress(idat)
    stride = W * 2 + 1
    return depth, colour, sorted(set(raw[y * stride] for y in range(H)))


def main():
    d = sys.argv[1]
    ours = os.path.join(d, "ours.png")
    im = Image.open(ours)
    if im.mode not in ("I;16", "I;16B", "I"):
        raise SystemExit("ours.png opened as mode %s, not 16-bit grey" % im.mode)
    if im.size != (W, H):
        raise SystemExit("ours.png is %s" % (im.size,))
    a = np.array(im).astype(np.int64).reshape(-1)
    want = np.array([value(i) for i in range(W * H)], np.int64)
    bad = int((a != want).sum())
    if bad:
        raise SystemExit("ours.png differs from the generator in %d values (first %d: read %d, wrote %d)"
                         % (bad, int(np.argmax(a != want)), a[np.argmax(a != want)], want[np.argmax(a != want)]))

    theirs = os.path.join(d, "theirs.png")
    img = np.array([[smooth(x, y) for x in range(W)] for y in range(H)], np.uint16)
    Image.fromarray(img).save(theirs)
    depth, colour, filters = row_filters(theirs)
    if depth != 16 or colour != 0:
        raise SystemExit("Pillow wrote depth %s colour type %s" % (depth, colour))
    if len(filters) < 3:
        raise SystemExit("Pillow's file uses only the row filters %s: the fixture is too easy" % filters)
    print("PNG16-OK pillow %s, its row filters %s" % (Image.__version__, filters))


if __name__ == "__main__":
    main()
