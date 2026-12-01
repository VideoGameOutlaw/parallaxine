// Direct RGB-D visual odometry: coarse-to-fine photometric alignment on SE(3), inverse compositional, Huber weights.
#include "core/parallel.hpp"
#include "motion/motion.hpp"
#include <algorithm>

namespace plx {

Pose directOdometry(const Img &a, const Img &depth, const Img &b, const Camera &cam, const Pose &init, const VoOptions &o) {
  const auto pa = pyramid(a, o.levels), pb = pyramid(b, o.levels);
  Pose T = init;
  for (int l = int(pa.size()) - 1; l >= 0; --l) {
    const Img &A = pa[size_t(l)], &B = pb[size_t(l)];
    const double s = 1.0 / (1 << l), fx = cam.fx * s, fy = cam.fy * s, cx = cam.cx * s, cy = cam.cy * s;
    Img gx, gy;
    gradient(A, gx, gy);
    struct Px { Vec3 X; double i; double J[6]; };
    std::vector<Px> px;
    for (int y = 2; y < A.h - 2; ++y)
      for (int x = 2; x < A.w - 2; ++x) {
        const int dx = x << l, dy = y << l;
        if (dx >= depth.w || dy >= depth.h) continue;
        const double z = double(depth.at(dx, dy));
        const double ix = double(gx.at(x, y)), iy = double(gy.at(x, y));
        if (z <= 0 || ix * ix + iy * iy < 1e-4) continue;
        // depth discontinuities inside the pixel footprint are unreliable
        bool edge = false;
        for (int k : {-1, 1}) {
          const double z1 = double(depth.clamped(dx + (k << l), dy)), z2 = double(depth.clamped(dx, dy + (k << l)));
          edge = edge || std::abs(z1 - z) > 0.08 * z || std::abs(z2 - z) > 0.08 * z;
        }
        if (edge) continue;
        Px p;
        p.X = vec3((x - cx) / fx * z, (y - cy) / fy * z, z);
        p.i = double(A.at(x, y));
        const double u = ix * fx / z, v = iy * fy / z, w = -(u * p.X[0] + v * p.X[1]) / z;
        const Vec3 g = vec3(u, v, w), r = cross(p.X, g);  // d/d omega of exp(w) X
        for (int k = 0; k < 3; ++k) {
          p.J[k] = r[k];
          p.J[3 + k] = g[k];
        }
        px.push_back(p);
      }
    if (px.size() < 50) continue;
    auto cost = [&](const Pose &P, MatX *H, VecX *g) {
      double c = 0;
      int n = 0;
      for (const Px &p : px) {
        const Vec3 q = P * p.X;
        if (q[2] <= 1e-6) continue;
        const double u = fx * q[0] / q[2] + cx, v = fy * q[1] / q[2] + cy;
        if (u < 1 || v < 1 || u > B.w - 2 || v > B.h - 2) continue;
        const double e = double(bilinear(B, u, v)) - p.i, ae = std::abs(e);
        const double w = ae < o.huber ? 1 : o.huber / ae;
        c += ae < o.huber ? e * e : 2 * o.huber * ae - o.huber * o.huber;
        ++n;
        if (H)
          for (int i = 0; i < 6; ++i) {
            (*g)[size_t(i)] += w * p.J[i] * e;
            for (int j = 0; j <= i; ++j) (*H)(i, j) += w * p.J[i] * p.J[j];
          }
      }
      return n > 30 ? c / n : 1e300;
    };
    double lam = 1e-4;
    for (int it = 0; it < o.iterations; ++it) {
      MatX H(6, 6);
      VecX g(6, 0.0), d;
      const double c = cost(T, &H, &g);
      for (int i = 0; i < 6; ++i)
        for (int j = 0; j < i; ++j) H(j, i) = H(i, j);
      bool ok = false;
      for (int tries = 0; tries < 6 && !ok; ++tries) {
        MatX L = H;
        for (int i = 0; i < 6; ++i) L(i, i) *= 1 + lam;
        if (solveCholesky(L, g, d)) {
          const Pose inc{expSO3(vec3(d[0], d[1], d[2])), vec3(d[3], d[4], d[5])};
          const Pose N = T * inc.inverse();
          if (cost(N, nullptr, nullptr) < c) {
            T = N;
            ok = true;
            lam = std::max(1e-9, lam * 0.2);
          }
        }
        if (!ok) lam *= 10;
      }
      double n = 0;
      for (double x : d) n += std::abs(x);
      if (!ok || n < 1e-8) break;
    }
  }
  return T;
}
}  // namespace plx
