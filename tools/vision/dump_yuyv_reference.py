"""The reference for tests/vision/test_yuyv.mojo: OpenCV's YUYV -> BGR on bytes from a small generator the test
repeats, as an FNV-1a hash and a few values.

    .pixi/envs/detect/bin/python tools/vision/dump_yuyv_reference.py
"""
import cv2
import numpy as np


def lcg_bytes(n, seed):
    out = np.empty(n, np.uint8)
    x = seed
    for i in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out[i] = (x >> 16) & 255
    return out


def fnv1a(data):
    h = 0xCBF29CE484222325
    for b in data.tobytes():
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def edge_cases():
    # every Y against the extreme and the neutral chroma values, to reach both clamps
    rows = []
    for u, v in ((0, 0), (0, 255), (255, 0), (255, 255), (128, 128), (16, 240), (240, 16)):
        row = np.empty((256, 2), np.uint8)
        row[:, 0] = np.arange(256)
        row[0::2, 1] = u
        row[1::2, 1] = v
        rows.append(row)
    return np.stack(rows)  # 7 x 256 x 2


print("cv2", cv2.__version__)
w, h = 64, 48
src = lcg_bytes(w * h * 2, 20261209).reshape(h, w, 2)
bgr = cv2.cvtColor(src, cv2.COLOR_YUV2BGR_YUYV)
rgb = cv2.cvtColor(src, cv2.COLOR_YUV2RGB_YUYV)
print("random 64x48 bgr fnv1a", fnv1a(bgr), "first", bgr.reshape(-1)[:6].tolist(), "last", bgr.reshape(-1)[-6:].tolist())
print("random 64x48 rgb fnv1a", fnv1a(rgb))
e = edge_cases()
eb = cv2.cvtColor(e, cv2.COLOR_YUV2BGR_YUYV)
print("edges 256x7 bgr fnv1a", fnv1a(eb), "min", int(eb.min()), "max", int(eb.max()),
      "zeros", int((eb == 0).sum()), "full", int((eb == 255).sum()))
