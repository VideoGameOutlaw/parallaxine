// Mean shift, SLIC, snakes, Poisson blending and seam carving.
#include "core/parallel.hpp"
#include "energy/energy.hpp"
#include <algorithm>
#include <limits>

namespace plx {

Img meanShift(const Img &im, double hs, double hr, int iterations) {
  Img out = im;
  const int r = int(std::ceil(hs));
  parallelFor(im.h, [&](int y) {
    for (int x = 0; x < im.w; ++x) {
      double px = x, py = y, c[3] = {};
      for (int k = 0; k < im.ch; ++k) c[k] = double(im.at(x, y, k));
      for (int it = 0; it < iterations; ++it) {
        double sx = 0, sy = 0, s[3] = {}, n = 0;
        for (int j = -r; j <= r; ++j)
          for (int i = -r; i <= r; ++i) {
            const int X = int(std::lround(px)) + i, Y = int(std::lround(py)) + j;
            if (!im.inside(X, Y) || (X - px) * (X - px) + (Y - py) * (Y - py) > hs * hs) continue;
            double d = 0;
            for (int k = 0; k < im.ch; ++k) d += std::pow(double(im.at(X, Y, k)) - c[k], 2);
            if (d > hr * hr) continue;
            sx += X;
            sy += Y;
            for (int k = 0; k < im.ch; ++k) s[k] += double(im.at(X, Y, k));
            ++n;
          }
        if (n == 0) break;
        double mv = std::abs(sx / n - px) + std::abs(sy / n - py);
        px = sx / n;
        py = sy / n;
        for (int k = 0; k < im.ch; ++k) {
          mv += 20 * std::abs(s[k] / n - c[k]);
          c[k] = s[k] / n;
        }
        if (mv < 0.05) break;
      }
      for (int k = 0; k < im.ch; ++k) out.at(x, y, k) = float(c[k]);
    }
  });
  return out;
}

ImgI slic(const Img &rgb, int regions, double compact, int iterations) {
  const int w = rgb.w, h = rgb.h;
  const double S = std::sqrt(double(w) * h / std::max(1, regions));
  struct C { double l, a, b, x, y, n; };
  std::vector<Vec3> lab(size_t(w) * size_t(h));
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      lab[size_t(y) * size_t(w) + size_t(x)] =
          rgb.ch >= 3 ? rgbToLab(double(rgb.at(x, y, 0)), double(rgb.at(x, y, 1)), double(rgb.at(x, y, 2))) : vec3(100 * double(rgb.at(x, y)), 0, 0);
  std::vector<C> cs;
  const int gx = std::max(1, int(std::lround(w / S))), gy = std::max(1, int(std::lround(h / S)));
  for (int j = 0; j < gy; ++j)
    for (int i = 0; i < gx; ++i) {
      const int x = int((i + 0.5) * w / gx), y = int((j + 0.5) * h / gy);
      const Vec3 &q = lab[size_t(y) * size_t(w) + size_t(x)];
      cs.push_back({q[0], q[1], q[2], double(x), double(y), 0});
    }
  ImgI out(w, h, 1, 0);
  for (int it = 0; it < iterations; ++it) {
    std::vector<double> best(lab.size(), 1e300);
    for (size_t k = 0; k < cs.size(); ++k) {
      const C &c = cs[k];
      for (int y = std::max(0, int(c.y - S)); y <= std::min(h - 1, int(c.y + S)); ++y)
        for (int x = std::max(0, int(c.x - S)); x <= std::min(w - 1, int(c.x + S)); ++x) {
          const size_t i = size_t(y) * size_t(w) + size_t(x);
          const Vec3 e = lab[i] - vec3(c.l, c.a, c.b);
          const double d = e.dot(e) + compact * compact * ((x - c.x) * (x - c.x) + (y - c.y) * (y - c.y)) / (S * S);
          if (d < best[i]) {
            best[i] = d;
            out.d[i] = int(k);
          }
        }
    }
    std::vector<C> nc(cs.size(), C{0, 0, 0, 0, 0, 0});
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const size_t i = size_t(y) * size_t(w) + size_t(x);
        C &c = nc[size_t(out.d[i])];
        c.l += lab[i][0]; c.a += lab[i][1]; c.b += lab[i][2];
        c.x += x; c.y += y; c.n += 1;
      }
    for (size_t k = 0; k < cs.size(); ++k)
      if (nc[k].n > 0) cs[k] = {nc[k].l / nc[k].n, nc[k].a / nc[k].n, nc[k].b / nc[k].n, nc[k].x / nc[k].n, nc[k].y / nc[k].n, nc[k].n};
  }
  // relabel connected parts; parts under a quarter of a cell join the neighbour seen first
  ImgI fin(w, h, 1, -1);
  int next = 0;
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      if (fin.at(x, y) >= 0) continue;
      std::vector<int> q{y * w + x};
      int adj = -1;
      fin.at(x, y) = next;
      for (size_t i = 0; i < q.size(); ++i) {
        const int X = q[i] % w, Y = q[i] / w;
        for (int k = 0; k < 4; ++k) {
          const int a = X + (k == 0) - (k == 1), b = Y + (k == 2) - (k == 3);
          if (a < 0 || b < 0 || a >= w || b >= h) continue;
          if (fin.at(a, b) < 0 && out.at(a, b) == out.at(x, y)) {
            fin.at(a, b) = next;
            q.push_back(b * w + a);
          } else if (fin.at(a, b) >= 0 && fin.at(a, b) != next) {
            adj = fin.at(a, b);
          }
        }
      }
      if (double(q.size()) < S * S / 4 && adj >= 0) {
        for (int i : q) fin.d[size_t(i)] = adj;
      } else {
        ++next;
      }
    }
  return fin;
}

std::vector<Vec2> snake(const Img &gray, std::vector<Vec2> p, double alpha, double beta, double kappa, int iterations, double sigma) {
  // Kass, Witkin, Terzopoulos: semi-implicit steps with a circulant pentadiagonal matrix.
  const int n = int(p.size());
  if (n < 5) return p;
  Img gx, gy;
  gradient(gaussian(gray, sigma), gx, gy);
  Img e(gray.w, gray.h);
  float mx = 1e-9f;
  for (size_t i = 0; i < e.d.size(); ++i) {
    e.d[i] = std::hypot(gx.d[i], gy.d[i]);
    mx = std::max(mx, e.d[i]);
  }
  for (float &v : e.d) v /= mx;
  Img ex, ey;
  gradient(e, ex, ey);
  MatX A(n, n);
  for (int i = 0; i < n; ++i) {
    A(i, i) = 1 + 2 * alpha + 6 * beta;
    A(i, (i + 1) % n) += -alpha - 4 * beta;
    A(i, (i + n - 1) % n) += -alpha - 4 * beta;
    A(i, (i + 2) % n) += beta;
    A(i, (i + n - 2) % n) += beta;
  }
  const MatX inv = inverseSpd(A);
  for (int it = 0; it < iterations; ++it) {
    std::vector<Vec2> q(p.size());
    for (int i = 0; i < n; ++i) {
      double fx = double(bilinear(ex, p[size_t(i)][0], p[size_t(i)][1])), fy = double(bilinear(ey, p[size_t(i)][0], p[size_t(i)][1]));
      const double m = std::hypot(fx, fy);
      const double f = m > 1e-6 ? kappa * std::min(1.0, m / 0.02) / m : 0;  // capped force
      q[size_t(i)] = p[size_t(i)] + vec2(fx, fy) * f;
    }
    for (int i = 0; i < n; ++i) {
      Vec2 s;
      for (int j = 0; j < n; ++j) s += q[size_t(j)] * inv(i, j);
      p[size_t(i)] = vec2(std::clamp(s[0], 0.0, gray.w - 1.0), std::clamp(s[1], 0.0, gray.h - 1.0));
    }
  }
  return p;
}

Img poissonBlend(const Img &src, const Img &dst, const Img8 &mask, int ox, int oy, double *residual) {
  Img out = dst;
  std::vector<int> id(size_t(dst.w) * size_t(dst.h), -1);
  std::vector<std::pair<int, int>> px;
  for (int y = 0; y < mask.h; ++y)
    for (int x = 0; x < mask.w; ++x) {
      const int X = x + ox, Y = y + oy;
      if (!mask.at(x, y) || X < 1 || Y < 1 || X >= dst.w - 1 || Y >= dst.h - 1) continue;
      id[size_t(Y) * size_t(dst.w) + size_t(X)] = int(px.size());
      px.push_back({X, Y});
    }
  const int n = int(px.size());
  double worst = 0;
  static const int dx[4] = {1, -1, 0, 0}, dy[4] = {0, 0, 1, -1};
  std::vector<std::array<int, 4>> nb(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < 4; ++k) nb[size_t(i)][size_t(k)] = id[size_t(px[size_t(i)].second + dy[k]) * size_t(dst.w) + size_t(px[size_t(i)].first + dx[k])];
  for (int c = 0; c < dst.ch; ++c) {
    VecX b(size_t(n), 0.0), x(size_t(n), 0.0), r, p, Ap(size_t(n), 0.0);
    for (int i = 0; i < n; ++i) {
      const auto [X, Y] = px[size_t(i)];
      const int sc = std::min(c, src.ch - 1);
      const double s0 = double(src.clamped(X - ox, Y - oy, sc));
      for (int k = 0; k < 4; ++k) {
        b[size_t(i)] += s0 - double(src.clamped(X - ox + dx[k], Y - oy + dy[k], sc));
        if (nb[size_t(i)][size_t(k)] < 0) b[size_t(i)] += double(dst.at(X + dx[k], Y + dy[k], c));
      }
      x[size_t(i)] = double(dst.at(X, Y, c));
    }
    auto apply = [&](const VecX &v, VecX &o) {
      for (int i = 0; i < n; ++i) {
        double s = 4 * v[size_t(i)];
        for (int k : nb[size_t(i)])
          if (k >= 0) s -= v[size_t(k)];
        o[size_t(i)] = s;
      }
    };
    apply(x, Ap);  // conjugate gradients
    r = b;
    double rr = 0, bb = 0;
    for (int i = 0; i < n; ++i) {
      r[size_t(i)] -= Ap[size_t(i)];
      rr += r[size_t(i)] * r[size_t(i)];
      bb += b[size_t(i)] * b[size_t(i)];
    }
    p = r;
    for (int it = 0; it < 4 * n + 100 && rr > 1e-18 * (bb + 1e-30); ++it) {
      apply(p, Ap);
      double pa = 0;
      for (int i = 0; i < n; ++i) pa += p[size_t(i)] * Ap[size_t(i)];
      const double al = rr / pa;
      double nr = 0;
      for (int i = 0; i < n; ++i) {
        x[size_t(i)] += al * p[size_t(i)];
        r[size_t(i)] -= al * Ap[size_t(i)];
        nr += r[size_t(i)] * r[size_t(i)];
      }
      for (int i = 0; i < n; ++i) p[size_t(i)] = r[size_t(i)] + nr / rr * p[size_t(i)];
      rr = nr;
    }
    apply(x, Ap);
    for (int i = 0; i < n; ++i) {
      worst = std::max(worst, std::abs(Ap[size_t(i)] - b[size_t(i)]));
      out.at(px[size_t(i)].first, px[size_t(i)].second, c) = float(x[size_t(i)]);
    }
  }
  if (residual) *residual = worst;
  return out;
}

std::vector<int> verticalSeam(const Img &e) {
  std::vector<double> m(e.d.begin(), e.d.end());
  auto at = [&](int x, int y) -> double & { return m[size_t(y) * size_t(e.w) + size_t(x)]; };
  for (int y = 1; y < e.h; ++y)
    for (int x = 0; x < e.w; ++x) {
      double b = at(x, y - 1);
      if (x) b = std::min(b, at(x - 1, y - 1));
      if (x + 1 < e.w) b = std::min(b, at(x + 1, y - 1));
      at(x, y) += b;
    }
  std::vector<int> s(size_t(e.h), 0);
  for (int x = 1; x < e.w; ++x)
    if (at(x, e.h - 1) < at(s.back(), e.h - 1)) s.back() = x;
  for (int y = e.h - 2; y >= 0; --y) {
    const int c = s[size_t(y + 1)];
    int b = c;
    if (c && at(c - 1, y) < at(b, y)) b = c - 1;
    if (c + 1 < e.w && at(c + 1, y) < at(b, y)) b = c + 1;
    s[size_t(y)] = b;
  }
  return s;
}
Img carve(const Img &rgb, int newW) {
  Img im = rgb;
  while (im.w > std::max(1, newW)) {
    Img gx, gy;
    gradient(toGray(im), gx, gy);
    for (size_t i = 0; i < gx.d.size(); ++i) gx.d[i] = std::abs(gx.d[i]) + std::abs(gy.d[i]);
    const auto s = verticalSeam(gx);
    Img o(im.w - 1, im.h, im.ch);
    for (int y = 0; y < im.h; ++y)
      for (int x = 0; x < o.w; ++x)
        for (int c = 0; c < im.ch; ++c) o.at(x, y, c) = im.at(x + (x >= s[size_t(y)]), y, c);
    im = std::move(o);
  }
  return im;
}
}  // namespace plx
