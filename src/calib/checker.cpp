// Checkerboard drawing and detection: saddle points, then grid growing with local prediction.
#include "calib/calib.hpp"
#include "features/features.hpp"
#include <algorithm>
#include <map>

namespace plx {

Img drawCheckerboard(int cols, int rows, int cell, int margin) {
  Img im((cols + 1) * cell + 2 * margin, (rows + 1) * cell + 2 * margin, 1, 1.0f);
  for (int y = 0; y < (rows + 1) * cell; ++y)
    for (int x = 0; x < (cols + 1) * cell; ++x)
      if ((x / cell + y / cell) % 2 == 0) im.at(x + margin, y + margin) = 0;
  return im;
}

namespace {
struct Saddle { double x, y; Vec2 u, v; };  // two edge directions
// Around a checker corner a small circle crosses four edges with opposite sectors alike.
bool saddleAt(const Img &im, double x, double y, double r, Saddle &s) {
  const int n = 32;
  double v[n], lo = 1e9, hi = -1e9;
  for (int i = 0; i < n; ++i) {
    v[i] = double(bilinear(im, x + r * std::cos(2 * M_PI * i / n), y + r * std::sin(2 * M_PI * i / n)));
    lo = std::min(lo, v[i]);
    hi = std::max(hi, v[i]);
  }
  if (hi - lo < 0.12) return false;
  const double mid = 0.5 * (lo + hi);
  std::vector<double> cr;
  for (int i = 0; i < n; ++i) {
    const double a = v[i] - mid, b = v[(i + 1) % n] - mid;
    if ((a > 0) != (b > 0)) cr.push_back(2 * M_PI * (i + a / (a - b)) / n);
  }
  if (cr.size() != 4) return false;
  for (int k = 0; k < 2; ++k) {
    double d = cr[size_t(k + 2)] - cr[size_t(k)];
    if (std::abs(d - M_PI) > 0.5) return false;
  }
  for (int k = 0; k < 4; ++k) {
    double d = cr[size_t((k + 1) % 4)] - cr[size_t(k)];
    if (d < 0) d += 2 * M_PI;
    if (d < 0.35) return false;
  }
  auto dir = [&](double a, double b) { return vec2(std::cos(a) - std::cos(b), std::sin(a) - std::sin(b)) * 0.5; };
  s = {x, y, dir(cr[0], cr[2]), dir(cr[1], cr[3])};
  return true;
}
}  // namespace

Pts2 findCheckerboard(const Img &gray, int cols, int rows) {
  Img gx, gy;
  gradient(gray, gx, gy);
  std::vector<Saddle> pts;
  for (const Corner &c : harris(gray, 1.5, 0.02, 3, 1200)) {
    double x = c.x, y = c.y;
    if (!refineCorner(gx, gy, x, y, 4)) continue;
    if (x < 5 || y < 5 || x > gray.w - 6 || y > gray.h - 6) continue;
    Saddle s;
    if (!saddleAt(gray, x, y, 4, s) && !saddleAt(gray, x, y, 3, s)) continue;
    bool dup = false;
    for (auto &p : pts) dup = dup || std::hypot(p.x - x, p.y - y) < 2;
    if (!dup) pts.push_back(s);
  }
  if (int(pts.size()) < cols * rows) return {};
  auto nearest = [&](const Vec2 &p, double tol) {
    int b = -1;
    double bd = tol;
    for (int i = 0; i < int(pts.size()); ++i) {
      const double d = std::hypot(pts[size_t(i)].x - p[0], pts[size_t(i)].y - p[1]);
      if (d < bd) {
        bd = d;
        b = i;
      }
    }
    return b;
  };
  auto along = [&](int i, const Vec2 &d) {  // nearest saddle inside a narrow cone
    int b = -1;
    double bd = 1e9;
    for (int k = 0; k < int(pts.size()); ++k) {
      if (k == i) continue;
      const Vec2 e = vec2(pts[size_t(k)].x - pts[size_t(i)].x, pts[size_t(k)].y - pts[size_t(i)].y);
      const double l = e.norm(), f = e.dot(d) / d.norm();
      if (f > 0.94 * l && l < bd) {
        bd = l;
        b = k;
      }
    }
    return b;
  };
  Vec2 cen;
  for (auto &p : pts) cen += vec2(p.x, p.y) / double(pts.size());
  std::vector<int> order;
  for (int i = 0; i < int(pts.size()); ++i) order.push_back(i);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    auto d = [&](int i) { return std::hypot(pts[size_t(i)].x - cen[0], pts[size_t(i)].y - cen[1]); };
    return d(a) < d(b);
  });
  for (size_t s = 0; s < std::min<size_t>(order.size(), 12); ++s) {
    std::map<std::pair<int, int>, int> grid;
    std::vector<char> used(pts.size(), 0);
    const int seed = order[s];
    const int r = along(seed, pts[size_t(seed)].u), d = along(seed, pts[size_t(seed)].v);
    if (r < 0 || d < 0 || r == d) continue;
    auto at = [&](int i) { return vec2(pts[size_t(i)].x, pts[size_t(i)].y); };
    grid[{0, 0}] = seed;
    grid[{1, 0}] = r;
    grid[{0, 1}] = d;
    used[size_t(seed)] = used[size_t(r)] = used[size_t(d)] = 1;
    bool grew = true;
    while (grew) {
      grew = false;
      const auto snapshot = grid;
      for (const auto &[key, id] : snapshot)
        for (int q = 0; q < 4; ++q) {
          const int dx = q == 0 ? 1 : q == 1 ? -1 : 0, dy = q == 2 ? 1 : q == 3 ? -1 : 0;
          const std::pair<int, int> t{key.first + dx, key.second + dy};
          if (grid.count(t)) continue;
          auto get = [&](int x, int y) {
            auto it = grid.find({x, y});
            return it == grid.end() ? -1 : it->second;
          };
          const int back = get(key.first - dx, key.second - dy);
          Vec2 pred;
          double step;
          if (back >= 0) {  // linear extrapolation
            pred = at(id) * 2 - at(back);
            step = (at(id) - at(back)).norm();
          } else {  // parallelogram with a neighbouring row
            bool ok = false;
            for (int sg : {1, -1}) {
              const int a = get(key.first + sg * dy, key.second + sg * dx), b = get(t.first + sg * dy, t.second + sg * dx);
              if (a < 0 || b < 0) continue;
              pred = at(id) + at(b) - at(a);
              step = (at(b) - at(a)).norm();
              ok = true;
              break;
            }
            if (!ok) continue;
          }
          const int f = nearest(pred, 0.35 * step);
          if (f < 0 || used[size_t(f)]) continue;
          used[size_t(f)] = 1;
          grid[t] = f;
          grew = true;
        }
    }
    if (int(grid.size()) < cols * rows) continue;
    int x0 = 1 << 20, y0 = 1 << 20, x1 = -x0, y1 = -y0;
    for (auto &[k, id] : grid) {
      x0 = std::min(x0, k.first); x1 = std::max(x1, k.first);
      y0 = std::min(y0, k.second); y1 = std::max(y1, k.second);
    }
    const bool swap = x1 - x0 + 1 == rows && y1 - y0 + 1 == cols && rows != cols;
    if (!swap && (x1 - x0 + 1 != cols || y1 - y0 + 1 != rows)) continue;
    Pts2 out;
    bool full = true;
    for (int j = 0; j < rows; ++j)
      for (int i = 0; i < cols; ++i) {
        auto it = grid.find(swap ? std::make_pair(x0 + j, y0 + i) : std::make_pair(x0 + i, y0 + j));
        if (it == grid.end()) {
          full = false;
          continue;
        }
        out.push_back(at(it->second));
      }
    if (!full) continue;
    // right-handed orientation, then the colour of the square before the first corner fixes the half turn
    const Vec2 ex = out[size_t(cols - 1)] - out[0], ey = out[size_t((rows - 1) * cols)] - out[0];
    if (ex[0] * ey[1] - ex[1] * ey[0] < 0)
      for (int j = 0; j < rows; ++j) std::reverse(out.begin() + j * cols, out.begin() + (j + 1) * cols);
    if ((cols + rows) % 2 == 1) {
      const Vec2 inside = (out[0] + out[1] + out[size_t(cols)] + out[size_t(cols + 1)]) / 4.0;
      const Vec2 right = (out[1] + out[2] + out[size_t(cols + 1)] + out[size_t(cols + 2)]) / 4.0;
      if (bilinear(gray, inside[0], inside[1]) > bilinear(gray, right[0], right[1])) std::reverse(out.begin(), out.end());
    }
    return out;
  }
  return {};
}
}  // namespace plx
