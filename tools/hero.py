#!/usr/bin/env python3
"""Composes docs/hero.png from what the engine itself renders and computes (standard library only)."""
import os, struct, subprocess, sys, tempfile, zlib

BIN = os.path.abspath(sys.argv[1])
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "hero.png")


def load(path):  # binary PPM written by the engine
    d = open(path, "rb").read().split(b"\n", 3)
    w, h = map(int, d[1].split())
    return w, h, d[3]


def main():
    with tempfile.TemporaryDirectory() as t:
        def run(*a):
            subprocess.run([BIN, *a], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        run("render", "--set", "stereo", "--out", t, "--size", "320x240", "--noise", "0")
        run("stereo", f"{t}/view00.png", f"{t}/view01.png", "--baseline", "0.35", "--out", f"{t}/disp.png")
        run("flow", f"{t}/view00.png", f"{t}/view01.png", "--out", f"{t}/flow.png")
        run("segment", f"{t}/view00.png", "--mode", "slic", "--regions", "160", "--out", f"{t}/slic.png")
        ims = []
        for n in ("view00", "view01", "disp", "flow", "slic"):
            run("convert", f"{t}/{n}.png", f"{t}/{n}.ppm")
            ims.append(load(f"{t}/{n}.ppm"))
    W, H = 820, 530
    px = bytearray()
    for y in range(H):
        for x in range(W):
            k = 1 - 0.10 * y / H + 0.02 * ((x * 7 + y * 13) % 5 == 0)
            px += bytes(min(255, int(c * k)) for c in (239, 191, 58))

    def put(x, y, c):
        if 0 <= x < W and 0 <= y < H:
            px[3 * (y * W + x):3 * (y * W + x) + 3] = bytes(c)

    def paste(im, ox, oy, scale, arch):
        w, h, d = im
        sw, sh = int(w * scale), int(h * scale)
        r = sw / 2
        for y in range(sh):
            for x in range(sw):
                top = 34 - 34 * (1 - ((x - r + 0.5) / r) ** 2) ** 0.5 if arch else 0
                if y < top:
                    continue
                i = 3 * (int(y / scale) * w + int(x / scale))
                v = d[i:i + 3]
                if arch:  # albumen tone
                    g = 0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2]
                    v = (int(24 + g * 0.86), int(22 + g * 0.83), int(24 + g * 0.74))
                put(ox + x, oy + y, v)
                if y < top + 1.5 or y > sh - 2 or x < 1 or x > sw - 2:
                    put(ox + x, oy + y, (60, 42, 12))
    paste(ims[0], 70, 24, 1.05, True)
    paste(ims[1], 414, 24, 1.05, True)
    for k in range(3):
        paste(ims[2 + k], 70 + 232 * k, 318, 0.675, False)
    for x in range(48, W - 48):  # ruled border
        for y in (8, H - 9):
            put(x, y, (120, 84, 20))
    for y in range(8, H - 8):
        for x in (48, W - 49):
            put(x, y, (120, 84, 20))

    def chunk(n, b):
        return struct.pack(">I", len(b)) + n + b + struct.pack(">I", zlib.crc32(n + b))
    raw = b"".join(b"\0" + bytes(px[3 * W * y:3 * W * (y + 1)]) for y in range(H))
    open(OUT, "wb").write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


main()
