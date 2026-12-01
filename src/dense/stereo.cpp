#include "core/parallel.hpp"
#include "dense/dense.hpp"
#include <algorithm>
#include <bit>

namespace plx {

Rectified rectify(const Camera &a, const Pose &pa, const Camera &b, const Pose &pb) {
  const Vec3 ca = pa.centre(), cb = pb.centre(), x = normalized(cb - ca);
  // the new optical axis is the mean of the old ones made orthogonal to the baseline
  Vec3 z = row(pa.R, 2) + row(pb.R, 2);
  z = normalized(z - x * z.dot(x));
  const Vec3 y = cross(z, x);
  Mat3 R;
  for (int j = 0; j < 3; ++j) {
    R(0, j) = x[j];
    R(1, j) = y[j];
    R(2, j) = z[j];
  }
  Rectified r;
  r.cam = a;
  r.cam.lens = Lens::pinhole;
  r.cam.k = {};
  r.cam.fx = r.cam.fy = 0.25 * (a.fx + a.fy + b.fx + b.fy);
  r.Ra = R * pa.R.t();
  r.Rb = R * pb.R.t();
  r.baseline = (cb - ca).norm();
  return r;
}
Img warpRectified(const Img &im, const Camera &orig, const Mat3 &R, const Camera &rect, int w, int h) {
  Img o(w, h, im.ch);
  parallelFor(h, [&](int y) {
    for (int x = 0; x < w; ++x) {
      const Vec3 d = R.t() * vec3((x - rect.cx) / rect.fx, (y - rect.cy) / rect.fy, 1);
      if (d[2] <= 0) continue;
      const Vec2 p = orig.project(d);
      if (p[0] < -0.5 || p[1] < -0.5 || p[0] > im.w - 0.5 || p[1] > im.h - 0.5) continue;
      for (int c = 0; c < im.ch; ++c) o.at(x, y, c) = bicubic(im, p[0], p[1], c);
    }
  });
  return o;
}

std::vector<uint64_t> censusTransform(const Img &g, int rx, int ry) {
  std::vector<uint64_t> out(g.d.size(), 0);
  parallelFor(g.h, [&](int y) {
    for (int x = 0; x < g.w; ++x) {
      uint64_t b = 0;
      const float c = g.at(x, y);
      for (int j = -ry; j <= ry; ++j)
        for (int i = -rx; i <= rx; ++i)
          if (i || j) b = b << 1 | (g.clamped(x + i, y + j) < c);
      out[size_t(y) * size_t(g.w) + size_t(x)] = b;
    }
  });
  return out;
}

SgmResult sgm(const Img &left, const Img &right, const SgmOptions &o) {
  const int w = left.w, h = left.h, D = o.maxDisparity;
  const auto cl = censusTransform(left), cr = censusTransform(right);
  auto at = [&](int x, int y) { return (size_t(y) * size_t(w) + size_t(x)) * size_t(D); };
  std::vector<uint16_t> C(size_t(w) * size_t(h) * size_t(D), 64);
  parallelFor(h, [&](int y) {
    for (int x = 0; x < w; ++x)
      for (int d = 0; d < D && d <= x; ++d)
        C[at(x, y) + size_t(d)] = uint16_t(std::popcount(cl[size_t(y) * size_t(w) + size_t(x)] ^ cr[size_t(y) * size_t(w) + size_t(x - d)]));
  });
  std::vector<uint16_t> S;
  if (o.aggregate) {
    S.assign(C.size(), 0);
    auto step = [&](const uint16_t *prev, const uint16_t *c, uint16_t *out, float di) {
      // prev == nullptr starts a path; p2 shrinks across strong intensity edges
      if (!prev) {
        std::copy(c, c + D, out);
        return;
      }
      const int p2 = std::max(o.p1 + 1, int(float(o.p2) / (1 + 12 * di)));
      int m = prev[0];
      for (int d = 1; d < D; ++d) m = std::min<int>(m, prev[d]);
      for (int d = 0; d < D; ++d) {
        int b = std::min<int>(prev[d], m + p2);
        if (d) b = std::min(b, prev[d - 1] + o.p1);
        if (d + 1 < D) b = std::min(b, prev[d + 1] + o.p1);
        out[d] = uint16_t(c[d] + b - m);
      }
    };
    // horizontal paths, one row per task
    parallelFor(h, [&](int y) {
      std::vector<uint16_t> a(static_cast<size_t>(D)), b(static_cast<size_t>(D));
      for (int dir : {1, -1}) {
        const uint16_t *prev = nullptr;
        for (int k = 0; k < w; ++k) {
          const int x = dir > 0 ? k : w - 1 - k;
          step(prev, &C[at(x, y)], b.data(), k ? std::abs(left.at(x, y) - left.at(x - dir, y)) : 0);
          for (int d = 0; d < D; ++d) S[at(x, y) + size_t(d)] = uint16_t(S[at(x, y) + size_t(d)] + b[size_t(d)]);
          std::swap(a, b);
          prev = a.data();
        }
      }
    });
    // six paths with a vertical component, each a sweep whose rows depend only on the previous row
    for (int dy : {1, -1})
      for (int dx : {0, 1, -1}) {
        std::vector<uint16_t> a(size_t(w) * size_t(D)), b(size_t(w) * size_t(D));
        for (int k = 0; k < h; ++k) {
          const int y = dy > 0 ? k : h - 1 - k;
          parallelFor(w, [&](int x) {
            const int px = x - dx;
            const bool has = k > 0 && px >= 0 && px < w;
            step(has ? &a[size_t(px) * size_t(D)] : nullptr, &C[at(x, y)], &b[size_t(x) * size_t(D)],
                 has ? std::abs(left.at(x, y) - left.at(px, y - dy)) : 0);
            for (int d = 0; d < D; ++d) S[at(x, y) + size_t(d)] = uint16_t(S[at(x, y) + size_t(d)] + b[size_t(x) * size_t(D) + size_t(d)]);
          });
          std::swap(a, b);
        }
      }
  } else {
    S = C;
  }
  SgmResult r{Img(w, h, 1, -1.0f), {}, w, h, D};
  std::vector<int> wl(size_t(w) * size_t(h), -1);
  parallelFor(h, [&](int y) {
    std::vector<int> wr(size_t(w), -1), br(size_t(w), 1 << 30);
    for (int x = 0; x < w; ++x) {
      const uint16_t *s = &S[at(x, y)];
      int b = 0;
      const int dm = std::min(D - 1, x);
      for (int d = 0; d <= dm; ++d) {
        if (s[d] < s[b]) b = d;
        if (s[d] < br[size_t(x - d)]) {
          br[size_t(x - d)] = s[d];
          wr[size_t(x - d)] = d;
        }
      }
      int second = 1 << 30;
      for (int d = 0; d <= dm; ++d)
        if (std::abs(d - b) > 1) second = std::min<int>(second, s[d]);
      if (o.leftRight && second < (1 << 30) && s[b] > o.uniqueness * second) continue;
      wl[size_t(y) * size_t(w) + size_t(x)] = b;
    }
    for (int x = 0; x < w; ++x) {
      const int d = wl[size_t(y) * size_t(w) + size_t(x)];
      if (d < 0) continue;
      if (o.leftRight && std::abs(wr[size_t(x - d)] - d) > o.lrTolerance) continue;
      const uint16_t *s = &S[at(x, y)];
      float f = float(d);
      if (d > 0 && d + 1 < D && d + 1 <= x) {  // V-shaped (equiangular) fit suits census costs better than a parabola
        const float a = s[d - 1], b = s[d], c = s[d + 1], den = std::max(a, c) - b;
        if (den > 0) f += 0.5f * (a - c) / den;
      }
      r.disparity.at(x, y) = f;
    }
  });
  r.cost = std::move(S);
  return r;
}
}  // namespace plx
