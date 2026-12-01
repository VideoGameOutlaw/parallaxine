#include "dense/dense.hpp"
#include "features/features.hpp"
#include <algorithm>

namespace plx {
namespace {
std::vector<float> flat(const Pts3 &p) {
  std::vector<float> f;
  for (auto &q : p)
    for (int k = 0; k < 3; ++k) f.push_back(float(q[k]));
  return f;
}
}  // namespace

Pts3 backProject(const Img &depth, const Camera &cam, const Pose &pose, int step) {
  Pts3 out;
  const Pose inv = pose.inverse();
  for (int y = 0; y < depth.h; y += step)
    for (int x = 0; x < depth.w; x += step) {
      Vec3 d;
      if (depth.at(x, y) <= 0 || !cam.ray(vec2(x, y), d)) continue;
      out.push_back(inv * (d * (double(depth.at(x, y)) / d[2])));
    }
  return out;
}

Pts3 estimateNormals(const Pts3 &p, int k) {
  const auto f = flat(p);
  const KdForest t(f, 3, 1, 1);
  Pts3 n(p.size());
  for (size_t i = 0; i < p.size(); ++i) {
    const auto nb = t.knn(&f[3 * i], k, 0);
    Vec3 m;
    for (auto &h : nb) m += p[size_t(h.id)];
    m = m / double(nb.size());
    MatX C(3, 3);
    for (auto &h : nb) {
      const Vec3 e = p[size_t(h.id)] - m;
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) C(a, b) += e[a] * e[b];
    }
    VecX w;
    MatX v;
    symEig(C, w, v);
    n[i] = vec3(v(0, 0), v(1, 0), v(2, 0));
  }
  return n;
}

IcpResult icpPointToPlane(const Pts3 &src, const Pts3 &dst, const Pts3 &nrm, const Pose &init, const IcpOptions &o) {
  IcpResult r;
  r.pose = init;
  const auto f = flat(dst);
  const KdForest tree(f, 3, 1, 1);
  for (int it = 0; it < o.iterations; ++it) {
    struct Pair { Vec3 p, n; double e; };
    std::vector<Pair> pairs;
    for (const Vec3 &s : src) {
      const Vec3 p = r.pose * s;
      const float q[3] = {float(p[0]), float(p[1]), float(p[2])};
      const auto h = tree.knn(q, 1, 0);
      if (h.empty() || double(h[0].d2) > o.maxDistance * o.maxDistance) continue;
      const size_t id = size_t(h[0].id);
      pairs.push_back({p, nrm[id], nrm[id].dot(p - dst[id])});
    }
    if (pairs.size() < 6) break;
    // Tukey weights with a scale from the median absolute residual
    std::vector<double> ab;
    for (auto &q : pairs) ab.push_back(std::abs(q.e));
    std::nth_element(ab.begin(), ab.begin() + long(ab.size() / 2), ab.end());
    const double c = std::max(1e-9, 4.685 * 1.4826 * ab[ab.size() / 2]);
    MatX A(6, 6);
    VecX g(6, 0.0);
    double s = 0, sw = 0;
    for (auto &q : pairs) {
      const double u = q.e / c, w = !o.robust ? 1 : std::abs(u) < 1 ? (1 - u * u) * (1 - u * u) : 0;
      const Vec3 a = cross(q.p, q.n);
      const double J[6] = {a[0], a[1], a[2], q.n[0], q.n[1], q.n[2]};
      for (int i = 0; i < 6; ++i) {
        g[size_t(i)] -= w * J[i] * q.e;
        for (int j = 0; j < 6; ++j) A(i, j) += w * J[i] * J[j];
      }
      s += w * q.e * q.e;
      sw += w;
    }
    const double tr = A(0, 0) + A(3, 3) + A(4, 4) + A(5, 5);
    for (int i = 0; i < 6; ++i) A(i, i) += 1e-10 * tr;
    VecX d;
    if (!solveCholesky(A, g, d)) break;
    const Mat3 R = expSO3(vec3(d[0], d[1], d[2]));
    r.pose = {R * r.pose.R, R * r.pose.t + vec3(d[3], d[4], d[5])};
    r.rms = std::sqrt(s / std::max(sw, 1e-12));
    r.pairs = int(pairs.size());
    r.iterations = it + 1;
    if (std::abs(d[0]) + std::abs(d[1]) + std::abs(d[2]) + std::abs(d[3]) + std::abs(d[4]) + std::abs(d[5]) < 1e-8) break;
  }
  return r;
}
}  // namespace plx
