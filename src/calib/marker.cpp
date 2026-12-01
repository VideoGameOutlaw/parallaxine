// Square binary markers: generated dictionary, renderer, and a detector that fits quadrilaterals to dark regions.
#include "calib/calib.hpp"
#include <algorithm>
#include <bit>

namespace plx {

uint64_t rotateCode(uint64_t c) {
  uint64_t r = 0;
  const int n = kMarkerBits;
  for (int y = 0; y < n; ++y)
    for (int x = 0; x < n; ++x)
      if (c >> (y * n + x) & 1) r |= 1ull << (x * n + (n - 1 - y));
  return r;
}
const std::vector<uint64_t> &markerCodes() {
  static const std::vector<uint64_t> codes = [] {
    std::vector<uint64_t> out;
    Rng g(360077);
    while (int(out.size()) < kMarkerCount) {
      const uint64_t c = g.next() & ((1ull << (kMarkerBits * kMarkerBits)) - 1);
      uint64_t r = c;
      bool ok = std::popcount(c) >= 12 && std::popcount(c) <= 24;
      for (int k = 0; k < 4 && ok; ++k) {
        if (k) ok = std::popcount(r ^ c) >= kMarkerDistance;
        for (size_t i = 0; i < out.size() && ok; ++i) ok = std::popcount(r ^ out[i]) >= kMarkerDistance;
        r = rotateCode(r);
      }
      if (ok) out.push_back(c);
    }
    return out;
  }();
  return codes;
}
MarkerId decodeMarker(uint64_t bits, int maxErrors) {
  MarkerId best;
  best.errors = maxErrors + 1;
  uint64_t r = bits;
  for (int k = 0; k < 4; ++k) {  // r is the observation turned k quarter turns clockwise
    for (int i = 0; i < kMarkerCount; ++i) {
      const int e = std::popcount(r ^ markerCodes()[size_t(i)]);
      if (e < best.errors) best = {i, k, e};
    }
    r = rotateCode(r);
  }
  return best;
}
Img drawMarker(int id, int cell, int quiet) {
  const int n = kMarkerBits + 2 + 2 * quiet;
  Img im(n * cell, n * cell, 1, 1.0f);
  const uint64_t c = markerCodes()[size_t(id)];
  for (int y = 0; y < im.h; ++y)
    for (int x = 0; x < im.w; ++x) {
      const int cx = x / cell - quiet, cy = y / cell - quiet;
      if (cx < 0 || cy < 0 || cx >= kMarkerBits + 2 || cy >= kMarkerBits + 2) continue;
      const int bx = cx - 1, by = cy - 1;
      const bool in = bx >= 0 && by >= 0 && bx < kMarkerBits && by < kMarkerBits;
      im.at(x, y) = in && (c >> (by * kMarkerBits + bx) & 1) ? 1.0f : 0.0f;
    }
  return im;
}

namespace {
double turn(const Vec2 &a, const Vec2 &b, const Vec2 &c) { return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]); }
Pts2 hull(Pts2 p) {
  std::sort(p.begin(), p.end(), [](const Vec2 &a, const Vec2 &b) { return a[0] != b[0] ? a[0] < b[0] : a[1] < b[1]; });
  Pts2 h;
  for (int pass = 0; pass < 2; ++pass) {
    const size_t base = h.size();
    for (auto &q : p) {
      while (h.size() >= base + 2 && turn(h[h.size() - 2], h.back(), q) <= 0) h.pop_back();
      h.push_back(q);
    }
    h.pop_back();
    std::reverse(p.begin(), p.end());
  }
  return h;
}
// Drops the hull vertex that costs least area until four remain.
bool toQuad(Pts2 h, Vec2 q[4], double &area, double &lost) {
  if (h.size() < 4) return false;
  auto areaOf = [](const Pts2 &v) {
    double s = 0;
    for (size_t i = 1; i + 1 < v.size(); ++i) s += turn(v[0], v[i], v[i + 1]);
    return s / 2;
  };
  const double full = areaOf(h);
  while (h.size() > 4) {
    size_t b = 0;
    double bv = 1e300;
    for (size_t i = 0; i < h.size(); ++i) {
      const double t = turn(h[(i + h.size() - 1) % h.size()], h[i], h[(i + 1) % h.size()]);
      if (t < bv) {
        bv = t;
        b = i;
      }
    }
    h.erase(h.begin() + long(b));
  }
  area = areaOf(h);
  lost = 1 - area / full;
  for (int i = 0; i < 4; ++i) q[i] = h[size_t(i)];
  return true;
}
// Moves each side onto the gradient ridge with subpixel precision and intersects neighbours.
bool refineQuad(const Img &im, Vec2 q[4]) {
  Vec3 line[4];
  for (int s = 0; s < 4; ++s) {
    const Vec2 a = q[s], b = q[(s + 1) % 4], d = (b - a) / (b - a).norm(), n = vec2(d[1], -d[0]);
    const double len = (b - a).norm();
    Pts2 pts;
    const int m = std::clamp(int(len), 8, 60);
    for (int i = 0; i < m; ++i) {
      const Vec2 c = a + (b - a) * (0.1 + 0.8 * (i + 0.5) / m);
      double g[13];
      int bi = -1;
      for (int k = 0; k < 13; ++k) {
        const double o = (k - 6) * 0.5;
        g[k] = double(bilinear(im, c[0] + n[0] * (o + 0.5), c[1] + n[1] * (o + 0.5)) - bilinear(im, c[0] + n[0] * (o - 0.5), c[1] + n[1] * (o - 0.5)));
        if (k && k < 12 && (bi < 0 || g[k] > g[bi])) bi = k;
      }
      if (g[bi] < 0.04) continue;
      // centroid of the positive ridge around the peak is steadier than a three-point parabola
      double w = 0, o = 0;
      for (int k = std::max(0, bi - 3); k <= std::min(12, bi + 3); ++k) {
        const double v = std::max(0.0, g[k]);
        w += v;
        o += v * (k - 6) * 0.5;
      }
      pts.push_back(c + n * (o / w));
    }
    if (int(pts.size()) < m / 2) return false;
    std::vector<char> keep(pts.size(), 1);
    for (int pass = 0; pass < 2; ++pass) {  // total least squares, outliers dropped once
      Vec2 mean;
      double k = 0;
      for (size_t i = 0; i < pts.size(); ++i)
        if (keep[i]) {
          mean += pts[i];
          ++k;
        }
      mean = mean / k;
      double xx = 0, xy = 0, yy = 0;
      for (size_t i = 0; i < pts.size(); ++i)
        if (keep[i]) {
          const Vec2 e = pts[i] - mean;
          xx += e[0] * e[0];
          xy += e[0] * e[1];
          yy += e[1] * e[1];
        }
      const double th = 0.5 * std::atan2(2 * xy, xx - yy);
      line[s] = vec3(-std::sin(th), std::cos(th), 0);
      line[s][2] = -(line[s][0] * mean[0] + line[s][1] * mean[1]);
      for (size_t i = 0; i < pts.size(); ++i) keep[i] = std::abs(hom(pts[i]).dot(line[s])) < 0.6;
      if (std::count(keep.begin(), keep.end(), 1) < 4) break;
    }
  }
  for (int s = 0; s < 4; ++s) {
    const Vec3 p = cross(line[(s + 3) % 4], line[s]);
    if (std::abs(p[2]) < 1e-9) return false;
    const Vec2 c = dehom(p);
    if ((c - q[s]).norm() > 6) return false;
    q[s] = c;
  }
  return true;
}
}  // namespace

std::vector<MarkerHit> findMarkers(const Img &gray) {
  std::vector<MarkerHit> out;
  for (int radius : {7, 15, 31}) {
    const Img8 dark = adaptiveThreshold(gray, radius, 0.03);
    std::vector<Component> comps;
    const ImgI lab = connectedComponents(dark, comps, true);
    for (const Component &c : comps) {
      const int w = c.x1 - c.x0 + 1, h = c.y1 - c.y0 + 1;
      if (w < 12 || h < 12 || w > gray.w * 0.98 || c.area < 40) continue;
      Pts2 border;
      for (int y = c.y0; y <= c.y1; ++y) {
        int a = -1, b = -1;
        for (int x = c.x0; x <= c.x1; ++x)
          if (lab.at(x, y) == c.label) {
            if (a < 0) a = x;
            b = x;
          }
        if (a >= 0) {
          border.push_back(vec2(a, y));
          border.push_back(vec2(b, y));
        }
      }
      Vec2 q[4];
      double area = 0, lost = 0;
      if (!toQuad(hull(border), q, area, lost) || area < 100 || lost > 0.12) continue;
      if (!refineQuad(gray, q)) continue;
      // hull() is counter-clockwise for y up, so clockwise on screen when y points down
      const double n = kMarkerBits + 2;
      const auto H = homographyDlt({vec2(0, 0), vec2(n, 0), vec2(n, n), vec2(0, n)}, {q[0], q[1], q[2], q[3]});
      if (!H) continue;
      double cell[kMarkerBits + 2][kMarkerBits + 2], lo = 0, outside = 0;
      auto read = [&](double cx, double cy) {
        double s = 0;
        for (int j = -1; j <= 1; ++j)
          for (int i = -1; i <= 1; ++i) {
            const Vec2 p = dehom(*H * vec3(cx + 0.22 * i, cy + 0.22 * j, 1));
            s += double(bilinear(gray, p[0], p[1])) / 9;
          }
        return s;
      };
      for (int y = 0; y < kMarkerBits + 2; ++y)
        for (int x = 0; x < kMarkerBits + 2; ++x) cell[y][x] = read(x + 0.5, y + 0.5);
      int nb = 0;
      for (int y = 0; y < kMarkerBits + 2; ++y)
        for (int x = 0; x < kMarkerBits + 2; ++x)
          if (!x || !y || x > kMarkerBits || y > kMarkerBits) {
            lo += cell[y][x];
            ++nb;
          }
      lo /= nb;
      for (int k = 0; k < kMarkerBits + 2; ++k)
        outside += (read(k + 0.5, -0.5) + read(k + 0.5, n + 0.5) + read(-0.5, k + 0.5) + read(n + 0.5, k + 0.5)) / (4 * n);
      if (outside - lo < 0.08) continue;
      const double mid = 0.5 * (lo + outside);
      int badBorder = 0;
      uint64_t bits = 0;
      for (int y = 0; y < kMarkerBits + 2; ++y)
        for (int x = 0; x < kMarkerBits + 2; ++x) {
          const bool white = cell[y][x] > mid;
          if (!x || !y || x > kMarkerBits || y > kMarkerBits)
            badBorder += white;
          else if (white)
            bits |= 1ull << ((y - 1) * kMarkerBits + x - 1);
        }
      if (badBorder > 3) continue;
      // two errors fewer than the code could correct, since random texture also reaches this point
      const MarkerId id = decodeMarker(bits, 4);
      if (id.id < 0) continue;
      MarkerHit m;
      m.code = id;
      // the observation must be turned id.rotation quarter turns clockwise: its top left is then corner 4 - rotation
      for (int k = 0; k < 4; ++k) m.corner[k] = q[(k + 4 - id.rotation) % 4];
      bool dup = false;
      for (auto &o : out) {
        if (o.code.id != id.id || (o.corner[0] - m.corner[0]).norm() >= 8) continue;
        dup = true;
        if (id.errors < o.code.errors) o = m;
      }
      if (!dup) out.push_back(m);
    }
  }
  std::stable_sort(out.begin(), out.end(), [](auto &a, auto &b) { return a.code.id < b.code.id; });
  return out;
}
}  // namespace plx
