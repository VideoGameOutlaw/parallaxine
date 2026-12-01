// Morphology, distance transform, components, Canny, Hough, MSER.
#include "image/image.hpp"
#include <algorithm>
#include <limits>
#include <numeric>

namespace plx {
namespace {
// van Herk / Gil-Werman: three comparisons per pixel whatever the radius.
template <class Op> void slide(std::vector<uint8_t> &v, int r, uint8_t border, Op op) {
  const int n = int(v.size()), k = 2 * r + 1, m = n + 2 * r;
  std::vector<uint8_t> x(size_t(m), border), g(size_t(m), 0), h(size_t(m), 0);
  std::copy(v.begin(), v.end(), x.begin() + r);
  for (int i = 0; i < m; ++i) g[i] = i % k ? op(g[i - 1], x[i]) : x[i];
  for (int i = m - 1; i >= 0; --i) h[i] = i == m - 1 || (i + 1) % k == 0 ? x[i] : op(h[i + 1], x[i]);
  for (int i = 0; i < n; ++i) v[i] = op(h[i], g[i + k - 1]);
}
template <class Op> Img8 morph(const Img8 &m, int r, uint8_t border, Op op) {
  Img8 o = m;
  std::vector<uint8_t> line;
  for (int y = 0; y < m.h; ++y) {
    line.assign(&o.at(0, y), &o.at(0, y) + m.w);
    slide(line, r, border, op);
    std::copy(line.begin(), line.end(), &o.at(0, y));
  }
  for (int x = 0; x < m.w; ++x) {
    line.resize(size_t(m.h));
    for (int y = 0; y < m.h; ++y) line[y] = o.at(x, y);
    slide(line, r, border, op);
    for (int y = 0; y < m.h; ++y) o.at(x, y) = line[y];
  }
  return o;
}
struct Dsu {
  std::vector<int> p;
  explicit Dsu(int n = 0) : p(size_t(n)) { std::iota(p.begin(), p.end(), 0); }
  int find(int a) {
    while (p[a] != a) a = p[a] = p[p[a]];
    return a;
  }
};
}  // namespace

Img8 erode(const Img8 &m, int r) { return morph(m, r, 255, [](uint8_t a, uint8_t b) { return std::min(a, b); }); }
Img8 dilate(const Img8 &m, int r) { return morph(m, r, 0, [](uint8_t a, uint8_t b) { return std::max(a, b); }); }

Img distanceTransform(const Img8 &mask) {
  // Felzenszwalb and Huttenlocher: lower envelope of parabolas, columns then rows.
  const double inf = 1e18;
  auto pass = [&](std::vector<double> &f) {
    const int n = int(f.size());
    std::vector<int> v(size_t(n), 0);
    std::vector<double> z(size_t(n + 1), 0.0), d(size_t(n), 0.0);
    int k = -1;
    for (int q = 0; q < n; ++q) {
      if (f[q] >= inf) continue;
      double s = -inf;
      while (k >= 0) {
        s = ((f[q] + double(q) * q) - (f[v[k]] + double(v[k]) * v[k])) / (2.0 * (q - v[k]));
        if (s > z[k]) break;
        --k;
      }
      if (k < 0) s = -inf;
      v[++k] = q;
      z[k] = s;
    }
    if (k < 0) return;
    for (int q = 0, j = 0; q < n; ++q) {
      while (j < k && z[j + 1] < q) ++j;
      d[q] = double(q - v[j]) * (q - v[j]) + f[v[j]];
    }
    f = d;
  };
  std::vector<double> g(mask.d.size());
  for (size_t i = 0; i < g.size(); ++i) g[i] = mask.d[i] ? inf : 0;
  std::vector<double> line(size_t(mask.h), 0.0);
  for (int x = 0; x < mask.w; ++x) {
    for (int y = 0; y < mask.h; ++y) line[y] = g[size_t(y) * size_t(mask.w) + size_t(x)];
    pass(line);
    for (int y = 0; y < mask.h; ++y) g[size_t(y) * size_t(mask.w) + size_t(x)] = line[y];
  }
  Img o(mask.w, mask.h);
  for (int y = 0; y < mask.h; ++y) {
    line.assign(g.begin() + long(y) * mask.w, g.begin() + long(y + 1) * mask.w);
    pass(line);
    for (int x = 0; x < mask.w; ++x) o.at(x, y) = line[x] >= inf ? std::numeric_limits<float>::infinity() : float(std::sqrt(line[x]));
  }
  return o;
}

ImgI connectedComponents(const Img8 &m, std::vector<Component> &out, bool eight) {
  Dsu u(m.w * m.h);
  auto join = [&](int a, int b) {
    a = u.find(a);
    b = u.find(b);
    if (a != b) u.p[std::max(a, b)] = std::min(a, b);
  };
  for (int y = 0; y < m.h; ++y)
    for (int x = 0; x < m.w; ++x) {
      if (!m.at(x, y)) continue;
      const int i = y * m.w + x;
      if (x && m.at(x - 1, y)) join(i, i - 1);
      if (y && m.at(x, y - 1)) join(i, i - m.w);
      if (eight && y && x && m.at(x - 1, y - 1)) join(i, i - m.w - 1);
      if (eight && y && x + 1 < m.w && m.at(x + 1, y - 1)) join(i, i - m.w + 1);
    }
  ImgI lab(m.w, m.h, 1, 0);
  std::vector<int> id(m.d.size(), 0);
  out.clear();
  for (int y = 0; y < m.h; ++y)
    for (int x = 0; x < m.w; ++x) {
      if (!m.at(x, y)) continue;
      const int r = u.find(y * m.w + x);
      if (!id[r]) {
        id[r] = int(out.size()) + 1;
        out.push_back({id[r], 0, x, y, x, y, 0, 0});
      }
      Component &c = out[id[r] - 1];
      lab.at(x, y) = id[r];
      ++c.area;
      c.x0 = std::min(c.x0, x); c.x1 = std::max(c.x1, x);
      c.y0 = std::min(c.y0, y); c.y1 = std::max(c.y1, y);
      c.cx += x;
      c.cy += y;
    }
  for (Component &c : out) {
    c.cx /= c.area;
    c.cy /= c.area;
  }
  return lab;
}
Img8 threshold(const Img &im, double t) {
  Img8 o(im.w, im.h);
  for (size_t i = 0; i < im.d.size(); ++i) o.d[i] = double(im.d[i]) > t ? 255 : 0;
  return o;
}
double otsu(const Img &im) {
  double hist[256] = {}, sum = 0, n = double(im.d.size());
  for (float v : im.d) ++hist[std::clamp(int(v * 255.0f + 0.5f), 0, 255)];
  for (int i = 0; i < 256; ++i) sum += i * hist[i];
  double w0 = 0, s0 = 0, best = -1;
  int t = 127;
  for (int i = 0; i < 255; ++i) {
    w0 += hist[i];
    s0 += i * hist[i];
    if (w0 == 0 || w0 == n) continue;
    const double d = s0 / w0 - (sum - s0) / (n - w0), v = w0 * (n - w0) * d * d;
    if (v > best) {
      best = v;
      t = i;
    }
  }
  return (t + 0.5) / 255;
}
Img8 adaptiveThreshold(const Img &im, int r, double bias) {
  const Integral in(im);
  Img8 o(im.w, im.h);
  for (int y = 0; y < im.h; ++y)
    for (int x = 0; x < im.w; ++x) {
      const int x0 = std::max(0, x - r), x1 = std::min(im.w, x + r + 1), y0 = std::max(0, y - r), y1 = std::min(im.h, y + r + 1);
      const double m = in.sum(x0, y0, x1, y1) / double((x1 - x0) * (y1 - y0));
      o.at(x, y) = double(im.at(x, y)) < m - bias ? 255 : 0;
    }
  return o;
}

Img8 canny(const Img &im, double sigma, double lo, double hi) {
  Img gx, gy;
  scharr(gaussian(im, sigma), gx, gy);
  Img mag(im.w, im.h);
  for (size_t i = 0; i < mag.d.size(); ++i) mag.d[i] = std::hypot(gx.d[i], gy.d[i]);
  Img8 o(im.w, im.h);
  std::vector<int> st;
  for (int y = 1; y + 1 < im.h; ++y)
    for (int x = 1; x + 1 < im.w; ++x) {
      const float m = mag.at(x, y);
      if (double(m) < lo) continue;
      // interpolate the two neighbours along the gradient
      const double ux = double(gx.at(x, y) / m), uy = double(gy.at(x, y) / m);
      const float a = bilinear(mag, x + ux, y + uy), b = bilinear(mag, x - ux, y - uy);
      if (m >= a && m > b) {
        o.at(x, y) = 1;
        if (double(m) >= hi) st.push_back(y * im.w + x);
      }
    }
  for (int i : st) o.d[i] = 255;
  while (!st.empty()) {
    const int i = st.back();
    st.pop_back();
    const int x = i % im.w, y = i / im.w;
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx)
        if (o.inside(x + dx, y + dy) && o.at(x + dx, y + dy) == 1) {
          o.at(x + dx, y + dy) = 255;
          st.push_back((y + dy) * im.w + x + dx);
        }
  }
  for (auto &v : o.d)
    if (v == 1) v = 0;
  return o;
}

std::vector<HoughLine> houghLines(const Img8 &e, int minVotes, int maxLines) {
  const int nt = 360, nr = 2 * int(std::ceil(std::hypot(e.w, e.h))) + 1, c = nr / 2;
  std::vector<int> acc(size_t(nt) * size_t(nr), 0);
  std::vector<double> cs(nt), sn(nt);
  for (int t = 0; t < nt; ++t) {
    cs[t] = std::cos(t * M_PI / nt);
    sn[t] = std::sin(t * M_PI / nt);
  }
  for (int y = 0; y < e.h; ++y)
    for (int x = 0; x < e.w; ++x)
      if (e.at(x, y))
        for (int t = 0; t < nt; ++t) ++acc[size_t(t) * size_t(nr) + size_t(c + int(std::lround(x * cs[t] + y * sn[t])))];
  std::vector<HoughLine> out;
  auto get = [&](int t, int r) {  // theta wraps with a sign change of rho
    if (t < 0) { t += nt; r = 2 * c - r; }
    if (t >= nt) { t -= nt; r = 2 * c - r; }
    return r < 0 || r >= nr ? 0 : acc[size_t(t) * size_t(nr) + size_t(r)];
  };
  for (int t = 0; t < nt; ++t)
    for (int r = 0; r < nr; ++r) {
      const int v = get(t, r);
      if (v < minVotes) continue;
      bool peak = true;
      for (int dt = -6; dt <= 6 && peak; ++dt)
        for (int dr = -6; dr <= 6; ++dr) {
          if (!dt && !dr) continue;
          const int o = get(t + dt, r + dr);
          if (o > v || (o == v && (dt < 0 || (dt == 0 && dr < 0)))) {
            peak = false;
            break;
          }
        }
      if (peak) out.push_back({double(r - c), t * M_PI / nt, v});
    }
  std::stable_sort(out.begin(), out.end(), [](auto &a, auto &b) { return a.votes > b.votes; });
  if (int(out.size()) > maxLines) out.resize(size_t(maxLines));
  return out;
}

std::vector<MserRegion> mser(const Img8 &im, int delta, int minArea, int maxArea, double maxVar) {
  // Component tree by union-find over pixels sorted by value. Each node is one extremal region
  // of one level; stability is the relative area change over +-delta levels on its branch.
  const int n = im.w * im.h;
  std::vector<int> order(size_t(n), 0), bucket(257, 0);
  for (uint8_t v : im.d) ++bucket[v + 1];
  std::partial_sum(bucket.begin(), bucket.end(), bucket.begin());
  for (int i = 0; i < n; ++i) order[bucket[im.d[i]]++] = i;
  struct Node { int level, parent, area; double sx, sy, sxx, sxy, syy; };
  std::vector<Node> node;
  std::vector<int> top(size_t(n), -1);  // set root -> its newest node
  Dsu u(n);
  std::vector<char> in(size_t(n), 0);
  for (int i : order) {
    const int lev = im.d[i], x = i % im.w, y = i / im.w;
    in[i] = 1;
    top[i] = int(node.size());
    node.push_back({lev, -1, 1, double(x), double(y), double(x) * x, double(x) * y, double(y) * y});
    const int nb[4] = {x ? i - 1 : -1, x + 1 < im.w ? i + 1 : -1, y ? i - im.w : -1, y + 1 < im.h ? i + im.w : -1};
    for (int j : nb) {
      if (j < 0 || !in[j]) continue;
      const int a = u.find(i), b = u.find(j);
      if (a == b) continue;
      int na = top[a], nb2 = top[b];
      // na is at the current level; absorb nb2 (same level: merge, lower level: becomes a child)
      if (node[nb2].level == lev && node[nb2].area > node[na].area) std::swap(na, nb2);
      Node &p = node[na];
      const Node &q = node[nb2];
      p.area += q.area;
      p.sx += q.sx; p.sy += q.sy; p.sxx += q.sxx; p.sxy += q.sxy; p.syy += q.syy;
      node[nb2].parent = na;
      u.p[b] = a;
      top[a] = na;
    }
  }
  const int m = int(node.size());
  std::vector<double> var(size_t(m), 1e9);
  auto canonicalUp = [&](int k) {  // skip nodes merged into an equal-level node
    while (node[k].parent >= 0 && node[node[k].parent].level == node[k].level) k = node[k].parent;
    return k;
  };
  std::vector<char> live(size_t(m), 0);
  for (int k = 0; k < m; ++k) live[k] = node[k].parent < 0 || node[node[k].parent].level != node[k].level;
  std::vector<int> big(size_t(m), -1);  // largest live child
  for (int k = 0; k < m; ++k) {
    if (!live[k] || node[k].parent < 0) continue;
    const int p = canonicalUp(node[k].parent);
    if (big[p] < 0 || node[k].area > node[big[p]].area) big[p] = k;
  }
  auto areaAt = [&](int k, int lev) {  // area of the region on this branch at a level >= node level
    while (node[k].parent >= 0) {
      const int p = canonicalUp(node[k].parent);
      if (node[p].level > lev) break;
      k = p;
    }
    return node[k].area;
  };
  for (int k = 0; k < m; ++k) {
    if (!live[k] || node[k].area < minArea || node[k].area > maxArea) continue;
    // The region is unchanged for every level from its own up to its parent's. Take the steadiest of those.
    const int p = node[k].parent < 0 ? -1 : canonicalUp(node[k].parent), end = p < 0 ? 255 : node[p].level - 1;
    for (int lev : {node[k].level, std::min(end, node[k].level + delta), std::max(node[k].level, end - delta)}) {
      int lo = k;
      while (big[lo] >= 0 && node[lo].level > lev - delta) lo = big[lo];
      const int under = node[lo].level <= lev - delta ? node[lo].area : 0;
      var[k] = std::min(var[k], double(areaAt(k, lev + delta) - under) / node[k].area);
    }
  }
  std::vector<MserRegion> out;
  for (int k = 0; k < m; ++k) {
    if (var[k] > maxVar) continue;
    const int p = node[k].parent < 0 ? -1 : canonicalUp(node[k].parent);
    if ((p >= 0 && var[p] < var[k]) || (big[k] >= 0 && var[big[k]] <= var[k])) continue;
    const Node &q = node[k];
    MserRegion r;
    r.area = q.area;
    r.level = q.level;
    r.cx = q.sx / q.area;
    r.cy = q.sy / q.area;
    r.variation = var[k];
    r.cov(0, 0) = q.sxx / q.area - r.cx * r.cx;
    r.cov(1, 1) = q.syy / q.area - r.cy * r.cy;
    r.cov(0, 1) = r.cov(1, 0) = q.sxy / q.area - r.cx * r.cy;
    out.push_back(r);
  }
  return out;
}
}  // namespace plx
