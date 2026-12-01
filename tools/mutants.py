#!/usr/bin/env python3
"""Planted bugs: each mutation is applied to a copy of the sources, and the named tests must then fail."""
import os, shutil, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OBJ = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build"))  # objects of a clean build
CXX = os.environ.get("CXX", "c++")
LD = ["-Wl,-adhoc_codesign"] if sys.platform == "darwin" else []
# file, original text, replacement, test filter
MUTANTS = [
    ("src/core/so3.hpp", "b = T(0.5) - q / T(24);", "b = T(0.25) - q / T(24);", "so3"),
    ("src/core/linalg.cpp", "d -= a(j, k) * a(j, k);", "d -= a(j, k) * a(j, k) * 0.999;", "linalg"),
    ("src/core/linalg.cpp", "for (double &v : r) v = -v;", "", "sturm"),
    ("src/image/zip.cpp", "const size_t dist = size_t(kDistBase[ds])", "const size_t dist = 1 + size_t(kDistBase[ds])", "zip"),
    ("src/image/zip.cpp", "if (a != adler(out))", "if (false && a != adler(out))", "zip"),
    ("src/image/png.cpp", "return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;", "return pa <= pb && pa < pc ? a : pb <= pc ? b : c;", "png+oracle"),
    ("src/image/shape.cpp", "(2.0 * (q - v[k]))", "(2.0 * (q - v[k]) + 1)", "distance"),
    ("src/image/shape.cpp", "if (eight && y && x + 1 < m.w", "if (eight && y && x + 2 < m.w", "components"),
    ("src/features/match.cpp", "far.bound = br.bound - old + diff * diff;", "far.bound = br.bound + old + diff * diff;", "kd_"),
    ("src/features/corners.cpp", "nx = (c * u - b * v) / dt", "nx = (c * u + b * v) / dt", "corner"),
    ("src/geom/fivepoint.cpp", "const Poly half = (EEt[0][0] + EEt[1][1] + EEt[2][2]) * 0.5;", "const Poly half = (EEt[0][0] + EEt[1][1] + EEt[2][2]) * 0.45;", "essential_5"),
    ("src/geom/fivepoint.cpp", "for (double z : roots) {", "for (double z : roots) {\n    if (z > 0) continue;", "essential_5"),
    ("src/geom/twoview.cpp", "0.5 * (d1 + dm) - d0, d3}", "0.5 * (d1 + dm) + d0, d3}", "fundamental_7"),
    ("src/geom/twoview.cpp", "for (double t : realRootsInterlace(p)) out.push_back(A * t + B);", "for (double t : realRootsInterlace(p)) { out.push_back(A * t + B); break; }", "fundamental_7"),
    ("src/geom/pose.cpp", "2 * (1 - cb2) * ca * ca - 4 * q", "2 * (1 - cb2) * ca * ca - 3.9 * q", "p3p"),
    ("src/geom/pose.cpp", "const double sg = det(d.u) * det(d.v) < 0 ? -1 : 1;\n  Similarity", "const double sg = 1;\n  Similarity", "alignment"),
    ("src/geom/pose.cpp", "for (int i = 0; i < 3; ++i) q[i] += f2 * f2 * mm[i];", "for (int i = 0; i < 3; ++i) q[i] += f2 * mm[i];", "triangulation"),
    ("src/geom/ransac.cpp", "p *= double(inliers - j) / double(n - j);", "p *= std::pow(double(inliers) / n, 0.7);", "stopping"),
    ("src/render/camera.cpp", "bb = g + 2 * b * b * dg + 6 * p1 * b + 2 * p2 * a;", "bb = g + 2 * b * b * dg + 2 * p1 * b + 2 * p2 * a;", "camera_jac"),
    ("src/calib/zhang.cpp", "const double dof = 2.0 * double(n) - m", "const double dof = 1.0 * double(n) - m", "calibration_error"),
    ("src/calib/marker.cpp", "for (int i = 0; i < kMarkerCount; ++i) {\n      const int e", "for (int i = 1; i < kMarkerCount; ++i) {\n      const int e", "marker_dict"),
    ("src/sfm/ba.cpp", "const Mat<2, 3> jr = -(j * skew(rx));", "const Mat<2, 3> jr = -(j * skew(rx + p.t));", "ba_jac"),
    ("src/sfm/ba.cpp", "if (B.var > A.var) continue;", "if (B.var >= A.var) continue;", "ba_schur"),
    ("src/sfm/graph.cpp", "if (j >= 0) b[size_t(k)][size_t(j)] += wt * w[k];", "if (j >= 0) b[size_t(k)][size_t(j)] -= wt * w[k];", "rotation_av"),
    ("src/dense/stereo.cpp", "f += 0.5f * (a - c) / den;", "f -= 0.5f * (a - c) / den;", "sgm"),
    ("src/dense/fusion.cpp", "if (!side) std::swap(q[1], q[3]);", "", "marching"),
    ("src/dense/icp.cpp", "const Vec3 a = cross(q.p, q.n);", "const Vec3 a = cross(q.n, q.p);", "icp"),
    ("src/motion/lk.cpp", "dx -= sx;", "dx += sx;", "lk_"),
    ("src/motion/track.cpp", "P(k, k + 2) += q / 2;", "P(k, k + 2) += q / 8;", "kalman"),
    ("src/motion/track.cpp", "v[size_t(j)] -= delta;", "v[size_t(j)] -= delta * (j > 2 ? 0.5 : 1);", "hungarian"),
    ("src/motion/flow.cpp", "else if (g2 > 1e-9f) f = -r / g2;", "else if (g2 > 1e-9f) f = r / g2;", "tvl1"),
    ("src/energy/maxflow.cpp", "a_[size_t(path[i] ^ 1)].cap += f;", "a_[size_t(path[i] ^ 1)].cap += 0;", "maxflow"),
    ("src/energy/maxflow.cpp", "take[size_t(q)] += A - C;", "take[size_t(q)] += C - A;", "alpha"),
    ("src/energy/segment.cpp", "b = std::min(b, at(x + 1, y - 1));", "b = std::min(b, at(x + 1, y - 1) + 1);", "seam"),
    ("src/energy/segment.cpp", "double s = 4 * v[size_t(i)];", "double s = 4.1 * v[size_t(i)];", "poisson"),
]


def main():
    survived = []
    with tempfile.TemporaryDirectory() as tmp:
        work = os.path.join(tmp, "p")
        for d in ("src", "tests", "cli"):
            shutil.copytree(os.path.join(ROOT, d), os.path.join(work, d))
        lib = sorted(f for f in os.listdir(OBJ) if f.startswith("src_") and f.endswith(".o"))
        tst = sorted(f for f in os.listdir(OBJ) if f.startswith("tests_") and f.endswith(".o"))
        cli = sorted(f for f in os.listdir(OBJ) if f.startswith("cli_") and f.endswith(".o"))
        for n, (path, old, new, filt) in enumerate(MUTANTS):
            full = os.path.join(work, path)
            text = open(full).read()
            if text.count(old) < 1:
                print(f"STALE   {path}: {old!r}")
                survived.append(path)
                continue
            open(full, "w").write(text.replace(old, new, 1))
            # a mutated header is compiled into the file that tests it through its own objects
            units = [path] if path.endswith(".cpp") else ["tests/t_core.cpp"]
            swap = {}
            for u in units:
                o = os.path.join(tmp, f"m{n}_" + os.path.basename(u) + ".o")
                subprocess.run([CXX, "-std=c++20", "-O1", "-w", "-Isrc", "-Itests", "-Icli", "-c", u, "-o", o], cwd=work, check=True)
                swap[u.replace("/", "_")[:-4] + ".o"] = o

            def link(objs, exe):
                subprocess.run([CXX, "-pthread", *[swap.get(f, os.path.join(OBJ, f)) for f in objs], *LD, "-o", exe], check=True)
            if filt.endswith("+oracle"):
                exe = os.path.join(tmp, f"c{n}")
                link(lib + cli, exe)
                cmd = [sys.executable, os.path.join(ROOT, "tools", "oracle.py"), exe]
            else:
                exe = os.path.join(tmp, f"t{n}")
                link(lib + tst, exe)
                cmd = [exe, filt]
            try:
                caught = subprocess.run(cmd, capture_output=True, timeout=120).returncode != 0
            except subprocess.TimeoutExpired:
                caught = True
            print(f"{'caught ' if caught else 'SURVIVED'} {path}: {new.strip()[:70] or '(line removed)'}", flush=True)
            if not caught:
                survived.append(path)
            open(full, "w").write(text)
            for o in swap.values():
                os.remove(o)
            os.remove(exe)
    print(f"{len(MUTANTS) - len(survived)} of {len(MUTANTS)} planted bugs caught")
    sys.exit(1 if survived else 0)


main()
