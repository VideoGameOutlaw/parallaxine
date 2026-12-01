// Plain-text access to the solvers, for the independent oracle: numbers in, numbers out, one case per run of input.
#include "args.hpp"
#include "energy/energy.hpp"
#include "geom/geom.hpp"
#include "dense/dense.hpp"
#include "motion/motion.hpp"
#include "sfm/sfm.hpp"
#include <algorithm>
#include <cstdio>
#include <iostream>

namespace cli {
namespace {
double number() {
  std::string t;
  if (!(std::cin >> t)) throw CodecError("input ended early");
  return parseNumber(t, "input");
}
int count(int hi) {
  const double v = number();
  if (v < 0 || v > hi || v != std::floor(v)) throw CodecError("bad count in input");
  return int(v);
}
void print(const double *v, int n) {
  for (int i = 0; i < n; ++i) std::printf("%s%.17g", i ? " " : "", v[i]);
  std::printf("\n");
}
}  // namespace

int cmdSolve(const Args &a) {
  if (a.pos.size() != 1) throw UsageError("solve needs one problem name");
  const std::string kind = a.pos[0];
  a.finish();
  const int cases = count(100000);
  for (int c = 0; c < cases; ++c) {
    if (kind == "homography") {  // n, then x y x' y'
      const int n = count(100000);
      Pts2 p, q;
      for (int i = 0; i < n; ++i) {
        const double x = number(), y = number(), u = number(), v = number();
        p.push_back(vec2(x, y));
        q.push_back(vec2(u, v));
      }
      const auto H = homographyDlt(p, q);
      if (H) print(H->a.data(), 9);
      else std::printf("none\n");
    } else if (kind == "p3p") {  // three rays, three points; prints the count and then R t per solution
      Vec3 r[3], X[3];
      for (auto &v : r)
        for (int k = 0; k < 3; ++k) v[k] = number();
      for (auto &v : X)
        for (int k = 0; k < 3; ++k) v[k] = number();
      const auto s = p3p(r, X);
      std::printf("%zu\n", s.size());
      for (auto &p : s) {
        double o[12];
        std::copy(p.R.a.begin(), p.R.a.end(), o);
        std::copy(p.t.a.begin(), p.t.a.end(), o + 9);
        print(o, 12);
      }
    } else if (kind == "essential") {  // five lines x y x' y'
      Pts2 p, q;
      for (int i = 0; i < 5; ++i) {
        const double x = number(), y = number(), u = number(), v = number();
        p.push_back(vec2(x, y));
        q.push_back(vec2(u, v));
      }
      const auto s = essential5(p, q);
      std::printf("%zu\n", s.size());
      for (auto &E : s) print(E.a.data(), 9);
    } else if (kind == "assign") {  // rows cols, then costs; negative costs allowed, "1e18" forbids
      const int n = count(400), m = count(400);
      MatX C(n, m);
      for (double &v : C.a) v = number();
      const auto r = hungarian(C);
      for (int i = 0; i < n; ++i) std::printf("%s%d", i ? " " : "", r[size_t(i)]);
      std::printf("\n");
    } else if (kind == "maxflow") {  // nodes arcs, then from to capacity; source 0, sink nodes-1
      const int n = count(100000), m = count(1000000);
      if (n < 2) throw CodecError("maxflow needs two nodes");
      MaxFlow f(n);
      for (int i = 0; i < m; ++i) {
        const int u = count(n - 1), v = count(n - 1);
        const double w = number();
        if (w < 0) throw CodecError("negative capacity");
        f.arc(u, v, w);
      }
      std::printf("%.17g\n", f.run(0, n - 1));
    } else if (kind == "project") {  // lens(0..2) nine parameters, point
      Camera cam;
      cam.lens = Lens(count(2));
      std::array<double, 9> p;
      for (double &v : p) v = number();
      cam.setParams(p);
      Vec3 X;
      for (int k = 0; k < 3; ++k) X[k] = number();
      const Vec2 u = cam.project(X);
      print(u.a.data(), 2);
    } else if (kind == "fundamental") {  // seven lines x y x' y'
      Pts2 p, q;
      for (int i = 0; i < 7; ++i) {
        const double x = number(), y = number(), u = number(), v = number();
        p.push_back(vec2(x, y));
        q.push_back(vec2(u, v));
      }
      const auto s = fundamental7(p, q);
      std::printf("%zu\n", s.size());
      for (auto &F : s) print(F.a.data(), 9);
    } else if (kind == "sgm") {  // width height disparities p1 p2, then left and right bytes; prints the disparities
      const int w = count(512), h = count(512);
      SgmOptions o;
      o.maxDisparity = count(128);
      o.p1 = count(1000);
      o.p2 = count(1000);
      o.leftRight = false;
      if (w < 1 || h < 1 || o.maxDisparity < 1) throw CodecError("bad size in input");
      Img l(w, h), r(w, h);
      for (Img *im : {&l, &r})
        for (float &v : im->d) v = float(count(255)) / 255.0f;
      const auto d = sgm(l, r, o).disparity;
      std::vector<double> v(d.d.begin(), d.d.end());
      print(v.data(), int(v.size()));
    } else if (kind == "bundle") {  // f views points obs; poses (R t); points; obs (view point x y); prints the two costs
      BaProblem p;
      Camera cam;
      cam.fx = cam.fy = number();
      cam.cx = cam.cy = 0;
      p.cams.push_back(cam);
      const int nv = count(60), np = count(5000), no = count(100000);
      if (nv < 2 || np < 1) throw CodecError("bundle needs two views and a point");
      for (int i = 0; i < nv; ++i) {
        Pose q;
        for (double &v : q.R.a) v = number();
        for (double &v : q.t.a) v = number();
        p.poses.push_back(q);
        p.camOf.push_back(0);
      }
      for (int i = 0; i < np; ++i) {
        Vec3 X;
        for (double &v : X.a) v = number();
        p.points.push_back(X);
      }
      for (int i = 0; i < no; ++i) {
        const int v = count(nv - 1), k = count(np - 1);
        const double x = number(), y = number();
        p.obs.push_back({v, k, vec2(x, y)});
      }
      const auto r = bundleAdjust(p, BaOptions{});
      const double out[2] = {r.initialCost, r.finalCost};
      print(out, 2);
    } else {
      throw UsageError("solve: unknown problem '" + kind + "'");
    }
  }
  return 0;
}
}  // namespace cli
