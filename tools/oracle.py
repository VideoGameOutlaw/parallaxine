#!/usr/bin/env python3
"""Independent checks of the parallaxine binary with nothing but the Python standard library.

Every reference here is written from scratch (exact rationals, brute force, zlib), shares no code with the
engine, and talks to it only through the command line.
"""
import itertools, json, math, os, random, re, struct, subprocess, sys, tempfile, zlib
from collections import deque
from fractions import Fraction

BIN = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "build/parallaxine")
rng = random.Random(20261)
checks = 0


def check(ok, what):
    global checks
    checks += 1
    if not ok:
        print("FAIL", what)
        sys.exit(1)


def run(*args, stdin=None, code=0):
    p = subprocess.run([BIN, *args], input=stdin, capture_output=True, text=True, timeout=300)
    check(p.returncode == code, f"{args}: exit {p.returncode} (wanted {code}) {p.stderr.strip()}")
    return p.stdout


# --- PNG ------------------------------------------------------------------------------------------
def png_chunks(data):
    check(data[:8] == b"\x89PNG\r\n\x1a\n", "signature")
    p = 8
    while p < len(data):
        n, t = struct.unpack(">I4s", data[p:p + 8])
        body = data[p + 8:p + 8 + n]
        check(zlib.crc32(t + body) == struct.unpack(">I", data[p + 8 + n:p + 12 + n])[0], "crc")
        yield t, body
        p += 12 + n


def png_decode(data):
    idat = b""
    for t, b in png_chunks(data):
        if t == b"IHDR":
            w, h, depth, kind, *_ = struct.unpack(">IIBBBBB", b)
        if t == b"IDAT":
            idat += b
    check(depth == 8, "depth")
    ch = {0: 1, 2: 3, 6: 4}[kind]
    raw, out, prev = zlib.decompress(idat), bytearray(), bytearray(w * ch)
    for y in range(h):
        f = raw[y * (w * ch + 1)]
        row = bytearray(raw[y * (w * ch + 1) + 1:(y + 1) * (w * ch + 1)])
        for i in range(w * ch):
            a = row[i - ch] if i >= ch else 0
            b, c = prev[i], prev[i - ch] if i >= ch else 0
            if f == 1: v = a
            elif f == 2: v = b
            elif f == 3: v = (a + b) // 2
            elif f == 4:
                q = a + b - c
                v = min((abs(q - a), 0, a), (abs(q - b), 1, b), (abs(q - c), 2, c))[2]
            else: v = 0
            row[i] = (row[i] + v) & 255
        out += row
        prev = row
    return w, h, ch, bytes(out)


ADAM = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]


def png_encode(w, h, depth, kind, get, level, lace, plte=None, trns=None, strategy=0):
    """get(x, y) gives the raw samples; filters are chosen at random per row."""
    n = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[kind]
    bpp = max(1, n * depth // 8)
    raw = bytearray()
    for x0, y0, dx, dy in (ADAM if lace else [(0, 0, 1, 1)]):
        xs, ys = range(x0, w, dx), range(y0, h, dy)
        if not len(xs) or not len(ys):
            continue
        prev = None
        for y in ys:
            bits = "".join(format(s, f"0{depth}b") for x in xs for s in get(x, y))
            bits += "0" * (-len(bits) % 8)
            row = bytearray(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))
            prev = prev or bytearray(len(row))
            f = rng.randrange(5)
            enc = bytearray()
            for i, v in enumerate(row):
                a = row[i - bpp] if i >= bpp else 0
                b, c = prev[i], prev[i - bpp] if i >= bpp else 0
                q = a + b - c
                pa = min((abs(q - a), 0, a), (abs(q - b), 1, b), (abs(q - c), 2, c))[2]
                enc.append((v - (0, a, b, (a + b) // 2, pa)[f]) & 255)
            raw += bytes([f]) + enc
            prev = row
    z = zlib.compressobj(level, zlib.DEFLATED, 15, 8, strategy)
    data = z.compress(bytes(raw)) + z.flush()

    def chunk(t, b):
        return struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b))
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, kind, 0, 0, lace))
    if plte: out += chunk(b"PLTE", plte)
    if trns: out += chunk(b"tRNS", trns)
    k = len(data) // 2
    return out + chunk(b"tEXt", b"k\0v") + chunk(b"IDAT", data[:k]) + chunk(b"IDAT", data[k:]) + chunk(b"IEND", b"")


def test_png(tmp):
    src, dst = os.path.join(tmp, "a.png"), os.path.join(tmp, "b.png")
    for trial in range(60):
        kind, depth = rng.choice([(0, 1), (0, 2), (0, 4), (0, 8), (0, 16), (2, 8), (2, 16), (3, 1), (3, 2), (3, 4), (3, 8), (4, 8), (4, 16), (6, 8), (6, 16)])
        w, h = rng.randint(1, 23), rng.randint(1, 23)
        n, top = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[kind], (1 << depth) - 1
        smooth = rng.random() < 0.5
        px = {(x, y): [min(top, (x * 9 + y * 5 + k) * top // 400) if smooth else rng.randint(0, top) for k in range(n)] for x in range(w) for y in range(h)}
        plte = bytes(rng.randrange(256) for _ in range(3 * (top + 1))) if kind == 3 else None
        trns = bytes(rng.randrange(256) for _ in range(rng.randint(1, top + 1))) if kind == 3 and rng.random() < 0.5 else None
        open(src, "wb").write(png_encode(w, h, depth, kind, lambda x, y: px[x, y], rng.randint(0, 9), rng.randint(0, 1), plte, trns, rng.choice([0, 1, 2, 3, 4])))
        run("convert", src, dst)
        W, H, ch, got = png_decode(open(dst, "rb").read())
        check((W, H) == (w, h), "png size")
        for y in range(h):
            for x in range(w):
                s = px[x, y]
                if kind == 3:
                    want = list(plte[3 * s[0]:3 * s[0] + 3]) + ([trns[s[0]] if s[0] < len(trns) else 255] if trns else [])
                else:
                    v = [(q * 255 + 32767) // 65535 if depth == 16 else q if depth == 8 else q * 255 // top for q in s]
                    want = v if kind in (0, 2, 6) else [v[0]] * 3 + [v[1]]
                check(list(got[(y * w + x) * ch:(y * w + x + 1) * ch]) == want, f"pixel kind {kind} depth {depth}")
    for bad in (b"", b"\x89PNG\r\n\x1a\n", open(src, "rb").read()[:-9], b"P6\n3 3\n255\nab", b"P9\n"):
        open(src, "wb").write(bad)
        run("convert", src, dst, code=1)


# --- solvers ---------------------------------------------------------------------------------------
def exact_homography(p, q):
    """Four-point homography by Gaussian elimination over the rationals, H[8] = 1."""
    rows = []
    for (x, y), (u, v) in zip(p, q):
        x, y, u, v = map(Fraction, (x, y, u, v))
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, v])
    for c in range(8):
        piv = next((r for r in range(c, 8) if rows[r][c] != 0), None)
        if piv is None:
            return None
        rows[c], rows[piv] = rows[piv], rows[c]
        rows[c] = [a / rows[c][c] for a in rows[c]]
        for r in range(8):
            if r != c and rows[r][c] != 0:
                rows[r] = [a - rows[r][c] * b for a, b in zip(rows[r], rows[c])]
    return [float(rows[r][8]) for r in range(8)] + [1.0]


def test_homography():
    cases, text = [], []
    for _ in range(300):
        p = [(rng.randint(-50, 50), rng.randint(-50, 50)) for _ in range(4)]
        q = [(a + rng.randint(-9, 9), b + rng.randint(-9, 9)) for a, b in p]
        cases.append((p, q))
        text.append("4 " + " ".join(f"{a} {b} {c} {d}" for (a, b), (c, d) in zip(p, q)))
    out = run("solve", "homography", stdin=f"{len(cases)}\n" + "\n".join(text)).splitlines()
    compared = 0
    for (p, q), line in zip(cases, out):
        want = exact_homography(p, q)
        if line == "none" or want is None:
            continue
        got = list(map(float, line.split()))
        # general position keeps both sides well conditioned
        area = min(abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) for s in (p, q) for a, b, c in itertools.combinations(s, 3))
        if area < 60 or abs(got[8]) < 1e-9:
            continue
        for a, b in zip(got, want):
            check(abs(a / got[8] - b) < 1e-5 * (1 + abs(b)), f"homography {a / got[8]} {b}")
        compared += 1
    check(compared > 100, f"homographies compared: {compared}")


def rotation():
    q = [rng.gauss(0, 1) for _ in range(4)]
    n = math.sqrt(sum(v * v for v in q))
    w, x, y, z = (v / n for v in q)
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def apply(R, t, X):
    return [sum(R[i][j] * X[j] for j in range(3)) + t[i] for i in range(3)]


def test_p3p_and_essential():
    text, truth = [], []
    while len(truth) < 300:
        R, t = rotation(), [rng.uniform(-.5, .5), rng.uniform(-.5, .5), rng.uniform(3, 6)]
        X = [[rng.gauss(0, .8) for _ in range(3)] for _ in range(3)]
        Y = [apply(R, t, x) for x in X]
        if min(y[2] for y in Y) < 0.5:
            continue
        truth.append((R, t, X, Y))
        text.append(" ".join(repr(v) for row in Y + X for v in row))
    it = iter(run("solve", "p3p", stdin=f"{len(truth)}\n" + "\n".join(text)).splitlines())
    hits = 0
    for R, t, X, Y in truth:
        best = 9
        for _ in range(int(next(it))):
            v = list(map(float, next(it).split()))
            S, s = [v[0:3], v[3:6], v[6:9]], v[9:]
            for x, y in zip(X, Y):
                z = apply(S, s, x)
                cr = [z[1] * y[2] - z[2] * y[1], z[2] * y[0] - z[0] * y[2], z[0] * y[1] - z[1] * y[0]]
                check(math.hypot(*cr) < 1e-5 * math.hypot(*z) * math.hypot(*y) and z[2] * y[2] > 0, "p3p ray")
            det = sum(S[0][i] * (S[1][(i + 1) % 3] * S[2][(i + 2) % 3] - S[1][(i + 2) % 3] * S[2][(i + 1) % 3]) for i in range(3))
            check(abs(det - 1) < 1e-9, "p3p rotation")
            best = min(best, max(abs(S[i][j] - R[i][j]) for i in range(3) for j in range(3)))
        hits += best < 1e-4
    check(hits >= 298, f"p3p truth found {hits}/300")
    text, truth = [], []
    while len(truth) < 300:
        R, t = rotation(), [rng.gauss(0, 1) for _ in range(3)]
        X = [[rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(3, 8)] for _ in range(5)]
        Y = [apply(R, t, x) for x in X]
        if min(abs(y[2]) for y in Y) < 0.5:
            continue
        truth.append((R, t))
        text.append(" ".join(repr(v) for x, y in zip(X, Y) for v in (x[0] / x[2], x[1] / x[2], y[0] / y[2], y[1] / y[2])))
    it = iter(run("solve", "essential", stdin=f"{len(truth)}\n" + "\n".join(text)).splitlines())
    hits = 0
    for R, t in truth:
        T = [[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]
        E = [sum(T[i][k] * R[k][j] for k in range(3)) for i in range(3) for j in range(3)]
        n = math.sqrt(sum(v * v for v in E))
        best = 9
        for _ in range(int(next(it))):
            v = list(map(float, next(it).split()))
            for s in (1, -1):
                best = min(best, max(abs(a / n - s * b) for a, b in zip(E, v)))
        hits += best < 1e-5
    check(hits >= 298, f"essential truth found {hits}/300")


def test_assignment():
    cases, text = [], []
    for _ in range(300):
        n, m = rng.randint(1, 5), rng.randint(1, 6)
        C = [[rng.randint(-9, 20) for _ in range(m)] for _ in range(n)]
        cases.append(C)
        text.append(f"{n} {m} " + " ".join(str(v) for r in C for v in r))
    for C, line in zip(cases, run("solve", "assign", stdin=f"{len(cases)}\n" + "\n".join(text)).splitlines()):
        n, m, a = len(C), len(C[0]), list(map(int, line.split()))
        used = [j for j in a if j >= 0]
        check(len(set(used)) == len(used) == min(n, m), "assignment size")
        cost = sum(C[i][j] for i, j in enumerate(a) if j >= 0)
        if n <= m: best = min(sum(C[i][p[i]] for i in range(n)) for p in itertools.permutations(range(m), n))
        else: best = min(sum(C[p[j]][j] for j in range(m)) for p in itertools.permutations(range(n), m))
        check(cost == best, f"assignment cost {cost} {best}")


def edmonds_karp(n, arcs):
    cap = [[0] * n for _ in range(n)]
    for a, b, c in arcs:
        cap[a][b] += c
    flow = 0
    while True:
        par = [-1] * n
        par[0], q = 0, deque([0])
        while q and par[n - 1] < 0:
            u = q.popleft()
            for v in range(n):
                if par[v] < 0 and cap[u][v] > 0:
                    par[v] = u
                    q.append(v)
        if par[n - 1] < 0:
            return flow
        f, v = 1 << 60, n - 1
        while v: f, v = min(f, cap[par[v]][v]), par[v]
        v = n - 1
        while v:
            cap[par[v]][v] -= f
            cap[v][par[v]] += f
            v = par[v]
        flow += f


def test_maxflow():
    cases, text = [], []
    for _ in range(200):
        n = rng.randint(2, 30)
        arcs = [(rng.randrange(n), rng.randrange(n), rng.randint(0, 50)) for _ in range(rng.randint(0, 6 * n))]
        arcs = [a for a in arcs if a[0] != a[1]]
        cases.append((n, arcs))
        text.append(f"{n} {len(arcs)} " + " ".join(f"{a} {b} {c}" for a, b, c in arcs))
    for (n, arcs), line in zip(cases, run("solve", "maxflow", stdin=f"{len(cases)}\n" + "\n".join(text)).splitlines()):
        check(float(line) == edmonds_karp(n, arcs), "max flow")


def test_projection():
    cases, text = [], []
    for k in range(300):
        lens = k % 3
        p = [300, 310, 160, 120] + [rng.uniform(-.05, .05) for _ in range(5)]
        X = [rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(1, 4)]
        cases.append((lens, p, X))
        text.append(" ".join(map(repr, [lens] + p + X)))
    for (lens, p, X), line in zip(cases, run("solve", "project", stdin=f"{len(cases)}\n" + "\n".join(text)).splitlines()):
        fx, fy, cx, cy, a, b, c, d, e = p
        x, y = X[0] / X[2], X[1] / X[2]
        r = math.hypot(x, y)
        if lens == 1:
            g = 1 + a * r**2 + b * r**4 + e * r**6
            x, y = x * g + 2 * c * x * y + d * (r * r + 2 * x * x), y * g + c * (r * r + 2 * y * y) + 2 * d * x * y
        if lens == 2:
            th = math.atan(r)
            s = (th + a * th**3 + b * th**5 + c * th**7 + d * th**9) / r
            x, y = x * s, y * s
        u, v = map(float, line.split())
        check(abs(u - fx * x - cx) + abs(v - fy * y - cy) < 1e-9, "projection")


# --- whole commands --------------------------------------------------------------------------------
def test_markers(tmp):
    codes = [int(l.split()[1], 16) for l in run("marker", "list").splitlines()]
    check(len(codes) == 64, "marker count")

    def turn(c):
        return sum(1 << (x * 6 + 5 - y) for y in range(6) for x in range(6) if c >> (6 * y + x) & 1)
    for i, c in enumerate(codes):
        r = c
        for k in range(4):
            for j, d in enumerate(codes):
                if i != j or k:
                    check(bin(r ^ d).count("1") >= 11, "marker distance")
            r = turn(r)
    path = os.path.join(tmp, "m.png")
    for i in range(0, 64, 7):
        run("marker", "draw", "--id", str(i), "--out", path, "--pixels", "10")
        hit = json.loads(run("marker", "detect", path))["markers"]
        check(len(hit) == 1 and hit[0]["id"] == i and hit[0]["errors"] == 0, "marker round trip")
        check(max(abs(a - b) for a, b in zip(hit[0]["corners"], [19.5, 19.5, 99.5, 19.5, 99.5, 99.5, 19.5, 99.5])) < 0.3, "marker corners")


def test_render_depth(tmp):
    """Depth of the analytic plane z = 0 and sphere, from the pose the tool reports."""
    js = os.path.join(tmp, "r.json")
    for scene in ("plane", "sphere"):
        run("render", "--scene", scene, "--eye", "0.7,-1.1,-3.5", "--target", "0.1,0.1,0", "--lens", "radtan", "--k=-0.1,0.02", "--out", os.path.join(tmp, "r.png"), "--json", js)
        d = json.load(open(js))
        R, t, c = d["pose"]["R"], d["pose"]["t"], d["camera"]
        C = [-sum(R[3 * i + j] * t[i] for i in range(3)) for j in range(3)]
        hit = 0
        for x, y, z in d["depth"]:
            # undistort by fixed-point iteration
            mx, my = (x - c["cx"]) / c["fx"], (y - c["cy"]) / c["fy"]
            a, b = mx, my
            for _ in range(200):
                g = 1 + c["k"][0] * (a * a + b * b) + c["k"][1] * (a * a + b * b)**2
                a, b = mx / g, my / g
            dr = [R[j] * a + R[3 + j] * b + R[6 + j] for j in range(3)]
            if scene == "plane":
                s = -C[2] / dr[2] if dr[2] else -1
                want = s if s > 0 and all(abs(C[k] + s * dr[k]) <= 20 for k in (0, 1)) else 0
            else:
                A, B, D = sum(v * v for v in dr), sum(u * v for u, v in zip(C, dr)), sum(v * v for v in C) - 1
                q = B * B - A * D
                want = (-B - math.sqrt(q)) / A if q >= 0 else 0
                if abs(q) < 1e-3: continue
            check(abs(z - want) < 1e-4 * (1 + want), f"{scene} depth {z} {want}")
            hit += z > 0
        check(hit > 100, "depth samples")


def test_segment(tmp):
    """A sphere over a plain sky, strokes drawn here, the silhouette known in closed form."""
    img, marks, out, js = (os.path.join(tmp, n) for n in ("i.png", "k.png", "o.png", "j.json"))
    run("render", "--scene", "sphere", "--eye", "0,0,-4", "--size", "160x120", "--f", "150", "--noise", "0.01", "--out", img, "--json", js)
    f, cx, cy = 150, 79.5, 59.5
    inside = lambda x, y, r=1.0: math.hypot((x - cx) / f, (y - cy) / f) < r / math.sqrt(16 - 1)
    grey = lambda x, y: [255] if inside(x, y, 0.75) and (x + y) % 9 < 3 else [0] if not inside(x, y, 1.4) and y % 10 < 3 else [128]
    open(marks, "wb").write(png_encode(160, 120, 8, 0, grey, 6, 0))
    run("segment", img, "--mode", "strokes", "--marks", marks, "--out", out)
    w, h, ch, px = png_decode(open(out, "rb").read())
    wrong = sum((px[(y * w + x) * ch] > 127) != inside(x, y) for y in range(h) for x in range(w))
    check(wrong < 160, f"segmentation: {wrong} wrong pixels of 19200")  # the outline itself is about 245 pixels long


def test_pipelines(tmp):
    d = os.path.join(tmp, "stereo")
    run("render", "--set", "stereo", "--out", d, "--size", "200x150")
    run("stereo", f"{d}/view00.png", f"{d}/view01.png", "--max", "48", "--baseline", "0.35", "--out", f"{tmp}/disp.png", "--ply", f"{tmp}/s.ply")
    head, body = open(f"{tmp}/s.ply").read().split("end_header\n")
    n = int(re.search(r"element vertex (\d+)", head).group(1))
    rows = body.splitlines()
    check(len(rows) == n > 15000, "ply rows")
    z = sorted(float(r.split()[2]) for r in rows)
    share = lambda depth: sum(abs(v / depth - 1) < 0.02 for v in z) / n
    check(share(6.5) > 0.25 and share(4.9) > 0.08, f"stereo depths {share(6.5)} {share(4.9)}")  # back wall and far box
    d = os.path.join(tmp, "boards")
    run("render", "--set", "boards", "--out", d, "--lens", "radtan", "--f", "560", "--k=-0.2,0.06")
    out = json.loads(run("calibrate", *[f"{d}/view{i:02d}.png" for i in range(12)], "--cell", "0.054545454545"))
    sd = out["stddev"]
    check(abs(out["camera"]["fx"] - 560) < max(1.5, 5 * sd[0]) and out["rms"] < 0.15, f"calibration {out['camera']}")
    run("calibrate", f"{d}/view00.png", f"{d}/view01.png", code=2)
    run("sfm", f"{d}/missing.png", f"{d}/view00.png", code=1)
    run("frobnicate", code=2)
    run("render", "--out", "x.png", "--noise", "abc", code=2)
    run("render", "--out", "x.png", "--bogus", "1", code=2)
    run("solve", "assign", stdin="1\n2 2\n1 2 3\n", code=1)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for t in (test_png, test_homography, test_p3p_and_essential, test_assignment, test_maxflow, test_projection, test_markers, test_render_depth, test_segment, test_pipelines):
            before = checks
            t(*([tmp] if t.__code__.co_argcount else []))
            print(f"{t.__name__:26s} {checks - before:7d} checks")
    print(f"oracle: {checks} checks passed")
