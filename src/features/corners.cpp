#include "core/parallel.hpp"
#include "features/features.hpp"
#include <algorithm>

namespace plx {
namespace {
std::vector<Corner> nonMax(const Img &s, int r, float thr, int border) {
  std::vector<Corner> out;
  for (int y = border; y < s.h - border; ++y)
    for (int x = border; x < s.w - border; ++x) {
      const float v = s.at(x, y);
      if (!(v > thr)) continue;
      bool ok = true;
      for (int j = -r; j <= r && ok; ++j)
        for (int i = -r; i <= r; ++i) {
          const float o = (i || j) ? s.clamped(x + i, y + j) : -1.0f;
          if (o > v || (o == v && (j < 0 || (j == 0 && i < 0)))) {
            ok = false;
            break;
          }
        }
      if (!ok) continue;
      // quadratic peak on the response
      auto peak = [](float a, float b, float c) {
        const float d = a - 2 * b + c;
        return d < 0 ? std::clamp(0.5f * (a - c) / d, -0.5f, 0.5f) : 0.0f;
      };
      out.push_back({double(float(x) + peak(s.clamped(x - 1, y), v, s.clamped(x + 1, y))),
                     double(float(y) + peak(s.clamped(x, y - 1), v, s.clamped(x, y + 1))), v});
    }
  std::stable_sort(out.begin(), out.end(), [](auto &a, auto &b) { return a.score > b.score; });
  return out;
}
}  // namespace

std::vector<Corner> harris(const Img &im, double sigma, double rel, int nms, int maxCount) {
  Img gx, gy;
  scharr(gaussian(im, 0.8), gx, gy);
  Img t(im.w, im.h, 3);
  for (int y = 0; y < im.h; ++y)
    for (int x = 0; x < im.w; ++x) {
      const float a = gx.at(x, y), b = gy.at(x, y);
      t.at(x, y, 0) = a * a;
      t.at(x, y, 1) = a * b;
      t.at(x, y, 2) = b * b;
    }
  t = gaussian(t, sigma);
  Img s(im.w, im.h);
  float mx = 0;
  for (int y = 0; y < im.h; ++y)
    for (int x = 0; x < im.w; ++x) {
      const float a = t.at(x, y, 0), b = t.at(x, y, 1), c = t.at(x, y, 2);
      s.at(x, y) = 0.5f * (a + c - std::sqrt((a - c) * (a - c) + 4 * b * b));  // smaller eigenvalue
      mx = std::max(mx, s.at(x, y));
    }
  auto out = nonMax(s, nms, float(rel) * mx, 4);
  if (int(out.size()) > maxCount) out.resize(size_t(maxCount));
  return out;
}

std::vector<Corner> fast9(const Img &im, double thr, int nms) {
  static const int cx[16] = {0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
  static const int cy[16] = {-3, -3, -2, -1, 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3};
  Img s(im.w, im.h);
  const float t = float(thr);
  parallelFor(im.h, [&](int y) {
    if (y < 3 || y + 3 >= im.h) return;
    for (int x = 3; x + 3 < im.w; ++x) {
      const float c = im.at(x, y);
      float d[16];
      for (int i = 0; i < 16; ++i) d[i] = im.at(x + cx[i], y + cy[i]) - c;
      // score: largest threshold for which nine contiguous samples are all brighter or all darker
      float best = 0;
      for (int i = 0; i < 16; ++i) {
        float lo = 1e9f, hi = 1e9f;
        for (int k = 0; k < 9; ++k) {
          lo = std::min(lo, d[(i + k) & 15]);
          hi = std::min(hi, -d[(i + k) & 15]);
        }
        best = std::max({best, lo, hi});
      }
      if (best > t) s.at(x, y) = best;
    }
  });
  return nonMax(s, nms, t, 4);
}

bool refineCorner(const Img &gx, const Img &gy, double &x, double &y, int r) {
  double px = x, py = y;
  for (int it = 0; it < 30; ++it) {
    double a = 0, b = 0, c = 0, u = 0, v = 0;
    for (int j = -r; j <= r; ++j)
      for (int i = -r; i <= r; ++i) {
        const double w = std::exp(-2.0 * (i * i + j * j) / ((r + 0.5) * (r + 0.5)));
        const double X = px + i, Y = py + j, dx = double(bilinear(gx, X, Y)), dy = double(bilinear(gy, X, Y));
        a += w * dx * dx;
        b += w * dx * dy;
        c += w * dy * dy;
        u += w * (dx * dx * X + dx * dy * Y);
        v += w * (dx * dy * X + dy * dy * Y);
      }
    const double dt = a * c - b * b;
    if (dt < 1e-14) return false;
    const double nx = (c * u - b * v) / dt, ny = (a * v - b * u) / dt;
    const double step = std::hypot(nx - px, ny - py);
    px = nx;
    py = ny;
    if (std::hypot(px - x, py - y) > r) return false;
    if (step < 1e-4) break;
  }
  x = px;
  y = py;
  return true;
}
bool refineCorner(const Img &im, double &x, double &y, int r) {
  Img gx, gy;
  gradient(im, gx, gy);
  return refineCorner(gx, gy, x, y, r);
}
}  // namespace plx
