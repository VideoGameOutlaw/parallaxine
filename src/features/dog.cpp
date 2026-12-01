// Difference-of-Gaussians keypoints with gradient-histogram descriptors, and an oriented FAST detector
// with rotated intensity-pair tests whose pattern is drawn from a fixed seed.
#include "core/parallel.hpp"
#include "features/features.hpp"
#include <algorithm>

namespace plx {
namespace {

struct Octave { std::vector<Img> g, d; double step; };

bool localise(const Octave &o, int s, int x, int y, const DogParams &p, double &ox, double &oy, double &os, float &val, int &fx, int &fy, int &fs) {
  for (int it = 0; it < 5; ++it) {
    const Img &a = o.d[s - 1], &b = o.d[s], &c = o.d[s + 1];
    const double dx = 0.5 * double(b.at(x + 1, y) - b.at(x - 1, y)), dy = 0.5 * double(b.at(x, y + 1) - b.at(x, y - 1)),
                 ds = 0.5 * double(c.at(x, y) - a.at(x, y));
    const double v2 = 2 * double(b.at(x, y));
    const double xx = double(b.at(x + 1, y) + b.at(x - 1, y)) - v2, yy = double(b.at(x, y + 1) + b.at(x, y - 1)) - v2,
                 ss = double(c.at(x, y) + a.at(x, y)) - v2;
    const double xy = 0.25 * double(b.at(x + 1, y + 1) - b.at(x - 1, y + 1) - b.at(x + 1, y - 1) + b.at(x - 1, y - 1));
    const double xs = 0.25 * double(c.at(x + 1, y) - c.at(x - 1, y) - a.at(x + 1, y) + a.at(x - 1, y));
    const double ys = 0.25 * double(c.at(x, y + 1) - c.at(x, y - 1) - a.at(x, y + 1) + a.at(x, y - 1));
    Mat3 H;
    H.a = {xx, xy, xs, xy, yy, ys, xs, ys, ss};
    if (std::abs(det(H)) < 1e-18) return false;
    const Vec3 off = -(inverse(H) * vec3(dx, dy, ds));
    if (std::abs(off[0]) < 0.6 && std::abs(off[1]) < 0.6 && std::abs(off[2]) < 0.6) {
      val = float(double(b.at(x, y)) + 0.5 * vec3(dx, dy, ds).dot(off));
      if (std::abs(double(val)) < p.contrast / p.scales) return false;
      const double tr = xx + yy, dt = xx * yy - xy * xy, e = p.edge;
      if (dt <= 0 || tr * tr * e >= (e + 1) * (e + 1) * dt) return false;
      ox = off[0]; oy = off[1]; os = off[2];
      fx = x; fy = y; fs = s;
      return true;
    }
    if (std::abs(off[0]) > 10 || std::abs(off[1]) > 10 || std::abs(off[2]) > 10) return false;
    x += int(std::lround(off[0]));
    y += int(std::lround(off[1]));
    s += int(std::lround(off[2]));
    if (s < 1 || s > p.scales || x < 5 || y < 5 || x >= b.w - 5 || y >= b.h - 5) return false;
  }
  return false;
}

std::vector<double> orientations(const Img &g, double x, double y, double sigma) {
  double h[36] = {};
  const double sw = 1.5 * sigma;
  const int r = int(std::lround(3 * sw)), ix = int(std::lround(x)), iy = int(std::lround(y));
  for (int j = -r; j <= r; ++j)
    for (int i = -r; i <= r; ++i) {
      const int X = ix + i, Y = iy + j;
      if (X < 1 || Y < 1 || X + 1 >= g.w || Y + 1 >= g.h) continue;
      const double dx = double(g.at(X + 1, Y) - g.at(X - 1, Y)), dy = double(g.at(X, Y + 1) - g.at(X, Y - 1));
      const double w = std::exp(-((X - x) * (X - x) + (Y - y) * (Y - y)) / (2 * sw * sw)) * std::hypot(dx, dy);
      double b = std::atan2(dy, dx) / (2 * M_PI) * 36;
      if (b < 0) b += 36;
      const int b0 = int(b) % 36;
      const double f = b - std::floor(b);
      h[b0] += w * (1 - f);
      h[(b0 + 1) % 36] += w * f;
    }
  for (int k = 0; k < 4; ++k) {
    double t[36];
    for (int i = 0; i < 36; ++i) t[i] = 0.25 * h[(i + 35) % 36] + 0.5 * h[i] + 0.25 * h[(i + 1) % 36];
    std::copy(t, t + 36, h);
  }
  const double mx = *std::max_element(h, h + 36);
  std::vector<double> out;
  if (mx <= 0) return out;
  for (int i = 0; i < 36; ++i) {
    const double a = h[(i + 35) % 36], b = h[i], c = h[(i + 1) % 36];
    if (b < 0.8 * mx || b <= a || b < c) continue;
    out.push_back((i + 0.5 * (a - c) / (a - 2 * b + c)) * 2 * M_PI / 36);
  }
  return out;
}

Desc describe(const Img &g, double x, double y, double sigma, double ang) {
  double h[4][4][8] = {};
  const double ca = std::cos(ang), sa = std::sin(ang), bw = 3 * sigma;
  const int r = int(std::ceil(bw * 2.5 * 1.41421357)), ix = int(std::lround(x)), iy = int(std::lround(y));
  for (int j = -r; j <= r; ++j)
    for (int i = -r; i <= r; ++i) {
      const int X = ix + i, Y = iy + j;
      if (X < 1 || Y < 1 || X + 1 >= g.w || Y + 1 >= g.h) continue;
      const double ux = (ca * (X - x) + sa * (Y - y)) / bw, uy = (-sa * (X - x) + ca * (Y - y)) / bw;
      const double bx = ux + 1.5, by = uy + 1.5;
      if (bx <= -1 || by <= -1 || bx >= 4 || by >= 4) continue;
      const double dx = double(g.at(X + 1, Y) - g.at(X - 1, Y)), dy = double(g.at(X, Y + 1) - g.at(X, Y - 1));
      double an = (std::atan2(dy, dx) - ang) / (2 * M_PI) * 8;
      an -= 8 * std::floor(an / 8);
      const double w = std::hypot(dx, dy) * std::exp(-(ux * ux + uy * uy) / 8);
      const int x0 = int(std::floor(bx)), y0 = int(std::floor(by)), a0 = int(an);
      for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
          for (int c = 0; c < 2; ++c) {
            const int xx = x0 + a, yy = y0 + b;
            if (xx < 0 || yy < 0 || xx > 3 || yy > 3) continue;
            h[yy][xx][(a0 + c) & 7] += w * (a ? bx - x0 : 1 - bx + x0) * (b ? by - y0 : 1 - by + y0) * (c ? an - a0 : 1 - an + a0);
          }
    }
  Desc d;
  double n = 0;
  for (int i = 0; i < 128; ++i) n += h[i / 32][(i / 8) % 4][i % 8] * h[i / 32][(i / 8) % 4][i % 8];
  n = std::sqrt(n) + 1e-12;
  double s = 0;
  for (int i = 0; i < 128; ++i) {
    d[i] = float(std::min(h[i / 32][(i / 8) % 4][i % 8] / n, 0.2));
    s += double(d[i]);
  }
  for (float &v : d) v = float(std::sqrt(double(v) / (s + 1e-12)));  // Hellinger normalisation
  return d;
}
}  // namespace

void detectDog(const Img &gray, const DogParams &p, std::vector<Keypoint> &kps, std::vector<Desc> &desc) {
  kps.clear();
  desc.clear();
  // Upsample so that input pixel x sits at 2x; the base then needs less extra blur.
  Img base = gray;
  if (p.upsample) {
    Mat3 H = diag3(0.5, 0.5, 1);
    base = warpHomography(gray, H, gray.w * 2 - 1, gray.h * 2 - 1);
  }
  const double have = p.upsample ? 1.0 : 0.5;
  base = gaussian(base, std::sqrt(p.sigma0 * p.sigma0 - have * have));
  std::vector<Octave> oct;
  double step = p.upsample ? 0.5 : 1.0;
  const double k = std::pow(2.0, 1.0 / p.scales);
  while (std::min(base.w, base.h) >= 16 && oct.size() < 6) {
    Octave o;
    o.step = step;
    o.g.push_back(base);
    for (int s = 1; s < p.scales + 3; ++s) {
      const double a = p.sigma0 * std::pow(k, s - 1), b = a * k;
      o.g.push_back(gaussian(o.g.back(), std::sqrt(b * b - a * a)));
    }
    for (int s = 0; s + 1 < int(o.g.size()); ++s) {
      Img d(base.w, base.h);
      for (size_t i = 0; i < d.d.size(); ++i) d.d[i] = o.g[s + 1].d[i] - o.g[s].d[i];
      o.d.push_back(std::move(d));
    }
    const Img &src = o.g[p.scales];
    Img nx((src.w + 1) / 2, (src.h + 1) / 2);
    for (int y = 0; y < nx.h; ++y)
      for (int x = 0; x < nx.w; ++x) nx.at(x, y) = src.at(2 * x, 2 * y);
    oct.push_back(std::move(o));
    base = std::move(nx);
    step *= 2;
  }
  struct Raw { Keypoint k; int oct, lev; double ox, oy, sig; };
  std::vector<Raw> raw;
  for (int oi = 0; oi < int(oct.size()); ++oi) {
    const Octave &o = oct[oi];
    std::vector<std::vector<Raw>> rows(size_t(o.d[0].h));
    parallelFor(o.d[0].h, [&](int y) {
      if (y < 5 || y >= o.d[0].h - 5) return;
      for (int s = 1; s <= p.scales; ++s)
        for (int x = 5; x < o.d[0].w - 5; ++x) {
          const float v = o.d[s].at(x, y);
          if (std::abs(double(v)) < 0.5 * p.contrast / p.scales) continue;
          bool mx = true, mn = true;
          for (int a = -1; a <= 1 && (mx || mn); ++a)
            for (int b = -1; b <= 1; ++b)
              for (int c = -1; c <= 1; ++c) {
                if (!a && !b && !c) continue;
                const float q = o.d[s + a].at(x + c, y + b);
                mx = mx && v > q;
                mn = mn && v < q;
              }
          if (!mx && !mn) continue;
          double ox, oy, os;
          float val;
          int fx, fy, fs;
          if (!localise(o, s, x, y, p, ox, oy, os, val, fx, fy, fs)) continue;
          Raw r;
          r.oct = oi;
          r.lev = fs;
          r.ox = fx + ox;
          r.oy = fy + oy;
          r.sig = p.sigma0 * std::pow(k, fs + os);
          r.k = {r.ox * o.step, r.oy * o.step, r.sig * o.step, 0, std::abs(val), oi};
          rows[size_t(y)].push_back(r);
        }
    });
    for (auto &v : rows) raw.insert(raw.end(), v.begin(), v.end());
  }
  std::stable_sort(raw.begin(), raw.end(), [](auto &a, auto &b) { return a.k.response > b.k.response; });
  // two extrema can converge to the same place
  std::vector<Raw> uniq;
  for (const Raw &r : raw) {
    bool dup = false;
    for (size_t i = uniq.size(); i-- > 0 && uniq[i].k.response == r.k.response;)
      dup = dup || (std::abs(uniq[i].k.x - r.k.x) < 1e-6 && std::abs(uniq[i].k.y - r.k.y) < 1e-6);
    if (!dup) uniq.push_back(r);
  }
  if (int(uniq.size()) > p.maxCount) uniq.resize(size_t(p.maxCount));
  std::vector<std::vector<std::pair<Keypoint, Desc>>> res(uniq.size());
  parallelFor(int(uniq.size()), [&](int i) {
    const Raw &r = uniq[size_t(i)];
    const Img &g = oct[r.oct].g[r.lev];
    for (double a : orientations(g, r.ox, r.oy, r.sig)) {
      Keypoint q = r.k;
      q.angle = a;
      res[size_t(i)].push_back({q, describe(g, r.ox, r.oy, r.sig, a)});
    }
  });
  for (auto &v : res)
    for (auto &q : v) {
      kps.push_back(q.first);
      desc.push_back(q.second);
    }
}

void detectOrb(const Img &gray, int levels, int maxCount, std::vector<Keypoint> &kps, std::vector<Bits> &desc) {
  static const auto pattern = [] {
    std::vector<std::array<double, 4>> p;
    Rng g(20251);
    while (p.size() < 256) {
      std::array<double, 4> q;
      for (double &v : q) v = g.normal() * 5.2;
      if (std::hypot(q[0], q[1]) < 13 && std::hypot(q[2], q[3]) < 13 && std::hypot(q[0] - q[2], q[1] - q[3]) > 2) p.push_back(q);
    }
    return p;
  }();
  kps.clear();
  desc.clear();
  const double f = 1.2;
  double s = 1, total = 0;
  for (int l = 0; l < levels; ++l) total += std::pow(f, -2 * l);
  for (int l = 0; l < levels; ++l, s *= f) {
    const int w = int(gray.w / s), h = int(gray.h / s);
    if (w < 48 || h < 48) break;
    Mat3 H = diag3(s, s, 1);
    const Img im = l ? warpHomography(gray, H, w, h) : gray;
    const Img sm = gaussian(im, 1.6);
    auto cs = fast9(im, 0.05, 2);
    const size_t quota = size_t(maxCount * std::pow(f, -2 * l) / total + 1);
    for (const Corner &c : cs) {
      if (c.x < 18 || c.y < 18 || c.x >= w - 18 || c.y >= h - 18) continue;
      double mx = 0, my = 0;
      for (int j = -12; j <= 12; ++j)
        for (int i = -12; i <= 12; ++i) {
          if (i * i + j * j > 144) continue;
          const double v = double(im.at(int(c.x + 0.5) + i, int(c.y + 0.5) + j));
          mx += i * v;
          my += j * v;
        }
      const double a = std::atan2(my, mx), ca = std::cos(a), sa = std::sin(a);
      Bits b{};
      for (size_t i = 0; i < 256; ++i) {
        const auto &q = pattern[i];
        const float u = bilinear(sm, c.x + ca * q[0] - sa * q[1], c.y + sa * q[0] + ca * q[1]);
        const float v = bilinear(sm, c.x + ca * q[2] - sa * q[3], c.y + sa * q[2] + ca * q[3]);
        if (u < v) b[i / 64] |= 1ull << (i % 64);
      }
      kps.push_back({c.x * s, c.y * s, s, a, c.score, l});
      desc.push_back(b);
      if (size_t(std::count_if(kps.begin(), kps.end(), [&](auto &k) { return k.octave == l; })) >= quota) break;
    }
  }
}
}  // namespace plx
