#include "core/parallel.hpp"
#include "motion/motion.hpp"
#include <algorithm>

namespace plx {

std::vector<LkTrack> trackLk(const Img &a, const Img &b, const std::vector<Vec2> &pts, const LkOptions &o) {
  const auto pa = pyramid(a, o.levels), pb = pyramid(b, o.levels);
  std::vector<Img> gx(pa.size()), gy(pa.size());
  for (size_t l = 0; l < pa.size(); ++l) scharr(pa[l], gx[l], gy[l]);
  std::vector<LkTrack> out(pts.size());
  const int r = o.radius, np = (2 * r + 1) * (2 * r + 1), nv = o.model == LkModel::affine ? 6 : 2;
  parallelFor(int(pts.size()), [&](int i) {
    LkTrack t{pts[size_t(i)][0], pts[size_t(i)][1], Mat<2, 2>::identity(), 0, true};
    double dx = 0, dy = 0;  // displacement at the current level
    std::vector<double> J(size_t(np * nv)), T(static_cast<size_t>(np)), W(static_cast<size_t>(np));
    for (int l = int(pa.size()) - 1; l >= 0 && t.ok; --l) {
      const double s = 1.0 / (1 << l), x0 = pts[size_t(i)][0] * s, y0 = pts[size_t(i)][1] * s;
      const Img &A = pa[size_t(l)], &B = pb[size_t(l)];
      if (l < int(pa.size()) - 1) {
        dx *= 2;
        dy *= 2;
      }
      MatX H(nv, nv);
      int k = 0;
      for (int v = -r; v <= r; ++v)
        for (int u = -r; u <= r; ++u, ++k) {
          T[size_t(k)] = double(bilinear(A, x0 + u, y0 + v));
          W[size_t(k)] = std::exp(-double(u * u + v * v) / (r * r));
          const double ix = double(bilinear(gx[size_t(l)], x0 + u, y0 + v)), iy = double(bilinear(gy[size_t(l)], x0 + u, y0 + v));
          double *j = &J[size_t(k * nv)];
          j[0] = ix;
          j[1] = iy;
          if (nv == 6) {
            j[2] = ix * u; j[3] = ix * v; j[4] = iy * u; j[5] = iy * v;
          }
          for (int p = 0; p < nv; ++p)
            for (int q = 0; q < nv; ++q) H(p, q) += W[size_t(k)] * j[p] * j[q];
        }
      // texture test on the translation block
      const double tr = H(0, 0) + H(1, 1), dt = H(0, 0) * H(1, 1) - H(0, 1) * H(0, 1);
      const double lmin = 0.5 * (tr - std::sqrt(std::max(0.0, tr * tr - 4 * dt)));
      if (lmin < 1e-3) {
        if (l == 0) t.ok = false;
        continue;
      }
      for (int p = 0; p < nv; ++p) H(p, p) += 1e-9 * tr;
      for (int it = 0; it < o.iterations; ++it) {
        VecX g(size_t(nv), 0.0), d;
        double res = 0, sw = 0;
        k = 0;
        for (int v = -r; v <= r; ++v)
          for (int u = -r; u <= r; ++u, ++k) {
            const double X = x0 + dx + t.A(0, 0) * u + t.A(0, 1) * v, Y = y0 + dy + t.A(1, 0) * u + t.A(1, 1) * v;
            const double e = double(bilinear(B, X, Y)) - T[size_t(k)];
            res += W[size_t(k)] * std::abs(e);
            sw += W[size_t(k)];
            for (int p = 0; p < nv; ++p) g[size_t(p)] += W[size_t(k)] * J[size_t(k * nv + p)] * e;
          }
        t.residual = res / sw;
        if (!solveCholesky(H, g, d)) {
          t.ok = false;
          break;
        }
        // compose with the inverse increment: A <- A (I + D)^-1
        Mat<2, 2> M = Mat<2, 2>::identity();
        if (nv == 6) {
          M(0, 0) += d[2]; M(0, 1) += d[3]; M(1, 0) += d[4]; M(1, 1) += d[5];
        }
        const double dm = M(0, 0) * M(1, 1) - M(0, 1) * M(1, 0);
        if (!(dm > 0.2)) {
          t.ok = false;
          break;
        }
        Mat<2, 2> Mi;
        Mi(0, 0) = M(1, 1) / dm; Mi(0, 1) = -M(0, 1) / dm; Mi(1, 0) = -M(1, 0) / dm; Mi(1, 1) = M(0, 0) / dm;
        const Mat<2, 2> N = t.A * Mi;
        const double sx = N(0, 0) * d[0] + N(0, 1) * d[1], sy = N(1, 0) * d[0] + N(1, 1) * d[1];
        t.A = N;
        dx -= sx;
        dy -= sy;
        if (std::hypot(sx, sy) < 1e-4) break;
      }
      if (x0 + dx < -r || y0 + dy < -r || x0 + dx > A.w + r || y0 + dy > A.h + r) t.ok = false;
    }
    t.x = pts[size_t(i)][0] + dx;
    t.y = pts[size_t(i)][1] + dy;
    if (t.residual > o.maxResidual || t.x < 0 || t.y < 0 || t.x > a.w - 1 || t.y > a.h - 1) t.ok = false;
    out[size_t(i)] = t;
  });
  return out;
}
}  // namespace plx
