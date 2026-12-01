// PatchMatch multi-view stereo: slanted planes per pixel, red-black propagation, random refinement, ZNCC.
#include "core/parallel.hpp"
#include "dense/dense.hpp"
#include <algorithm>

namespace plx {
namespace {
struct Plane { double z; Vec3 n; };  // depth along the optical axis and camera-frame normal facing the camera

struct Cost {
  const MvsView &ref;
  const std::vector<MvsView> &src;
  int r;
  std::vector<Mat3> KR;   // K_src R_rel
  std::vector<Vec3> Kt;
  Mat3 Ki;
  Cost(const MvsView &a, const std::vector<MvsView> &s, int radius) : ref(a), src(s), r(radius), Ki(inverse(a.cam.K())) {
    for (const auto &v : s) {
      const Pose rel = v.pose * a.pose.inverse();
      KR.push_back(v.cam.K() * rel.R);
      Kt.push_back(v.cam.K() * rel.t);
    }
  }
  Vec3 ray(double x, double y) const { return Ki * vec3(x, y, 1); }
  double operator()(int x, int y, const Plane &p) const {
    // n.X = d on the plane; X = ray * d / (n.ray)
    const double d = p.n.dot(ray(x, y)) * p.z;
    if (d > -1e-9) return 2;
    double c[8];
    int m = 0;
    for (size_t v = 0; v < src.size() && m < 8; ++v) {
      const Mat3 H = (KR[v] + outer(Kt[v], p.n) / d) * Ki;
      double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0, sw = 0;
      const double a0 = double(ref.gray.at(x, y));
      bool out = false;
      for (int j = -r; j <= r && !out; j += 2)
        for (int i = -r; i <= r; i += 2) {
          const Vec3 q = H * vec3(x + i, y + j, 1);
          if (q[2] <= 1e-9) {
            out = true;
            break;
          }
          const double u = q[0] / q[2], w = q[1] / q[2];
          if (u < 0 || w < 0 || u > src[v].gray.w - 1 || w > src[v].gray.h - 1) {
            out = true;
            break;
          }
          const double a = double(ref.gray.clamped(x + i, y + j)), b = double(bilinear(src[v].gray, u, w));
          const double wt = std::exp(-std::abs(a - a0) / 0.12 - double(i * i + j * j) / (2.0 * r * r));
          sw += wt; sa += wt * a; sb += wt * b; saa += wt * a * a; sbb += wt * b * b; sab += wt * a * b;
        }
      if (out) continue;
      sa /= sw; sb /= sw;
      const double va = saa / sw - sa * sa, vb = sbb / sw - sb * sb;
      c[m++] = va < 1e-6 || vb < 1e-6 ? 1.0 : 1 - (sab / sw - sa * sb) / std::sqrt(va * vb);
    }
    if (!m) return 2;
    std::sort(c, c + m);  // occlusion: trust the better half
    const int k = std::max(1, (m + 1) / 2);
    double s = 0;
    for (int i = 0; i < k; ++i) s += c[i] / k;
    return s;
  }
};
}  // namespace

MvsResult patchMatch(const MvsView &ref, const std::vector<MvsView> &src, const MvsOptions &o) {
  const int w = ref.gray.w, h = ref.gray.h;
  const Cost cost(ref, src, o.radius);
  std::vector<Plane> pl(size_t(w) * size_t(h));
  std::vector<double> c(pl.size());
  auto facing = [&](Vec3 n, const Vec3 &ray) {
    if (n.dot(ray) > 0) n = -n;
    return n;
  };
  parallelFor(h, [&](int y) {
    Rng g(o.seed * 7919 + uint64_t(y));
    for (int x = 0; x < w; ++x) {
      Plane p;
      p.z = 1 / g.uniform(1 / o.zMax, 1 / o.zMin);
      p.n = facing(normalized(Vec3{{g.normal() * 0.5, g.normal() * 0.5, -1}}), cost.ray(x, y));
      const size_t i = size_t(y) * size_t(w) + size_t(x);
      pl[i] = p;
      c[i] = cost(x, y, p);
    }
  });
  for (int it = 0; it < o.iterations; ++it)
    for (int colour = 0; colour < 2; ++colour)
      parallelFor(h, [&](int y) {
        Rng g(o.seed * 104729 + uint64_t(it * 2 + colour) * 1299709 + uint64_t(y));
        for (int x = (y + colour) & 1; x < w; x += 2) {
          const size_t i = size_t(y) * size_t(w) + size_t(x);
          const Vec3 ray = cost.ray(x, y);
          auto attempt = [&](const Plane &p) {
            if (!(p.z > o.zMin && p.z < o.zMax) || p.n.dot(ray) > -0.1 * ray.norm()) return;
            const double v = cost(x, y, p);
            if (v < c[i]) {
              c[i] = v;
              pl[i] = p;
            }
          };
          static const int nb[8][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}, {-5, 0}, {5, 0}, {0, -5}, {0, 5}};  // opposite colour only
          for (const auto &d : nb) {
            const int xx = x + d[0], yy = y + d[1];
            if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
            const Plane &q = pl[size_t(yy) * size_t(w) + size_t(xx)];
            const double z = q.n.dot(cost.ray(xx, yy)) * q.z / q.n.dot(ray);  // extend the neighbour's plane
            if (std::isfinite(z)) attempt({z, q.n});
          }
          double dz = 0.5 * (1 / o.zMin - 1 / o.zMax), dn = 0.6;
          for (int k = 0; k < 6; ++k, dz *= 0.35, dn *= 0.5) {
            const double iz = 1 / pl[i].z + g.uniform(-dz, dz);
            attempt({iz > 0 ? 1 / iz : -1, facing(normalized(pl[i].n + randomVec(g, dn * 0.5)), ray)});
            if (k > 1) attempt({pl[i].z, facing(normalized(pl[i].n + randomVec(g, dn * 0.5)), ray)});
          }
        }
      });
  MvsResult r{Img(w, h), Image<float>(w, h, 3), Img(w, h)};
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * size_t(w) + size_t(x);
      r.cost.at(x, y) = float(c[i]);
      if (c[i] > o.maxCost) continue;
      r.depth.at(x, y) = float(pl[i].z);
      for (int k = 0; k < 3; ++k) r.normal.at(x, y, k) = float(pl[i].n[k]);
    }
  return r;
}
}  // namespace plx
