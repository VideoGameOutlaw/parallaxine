// Colour conversion, linear filters, pyramids and resampling.
#include "core/parallel.hpp"
#include "image/image.hpp"
#include <algorithm>
#include <complex>

namespace plx {

Img toFloat(const Img8 &im) {
  Img o(im.w, im.h, im.ch);
  for (size_t i = 0; i < im.d.size(); ++i) o.d[i] = float(im.d[i]) / 255.0f;
  return o;
}
Img8 toByte(const Img &im) {
  Img8 o(im.w, im.h, im.ch);
  for (size_t i = 0; i < im.d.size(); ++i) o.d[i] = uint8_t(std::clamp(im.d[i] * 255.0f + 0.5f, 0.0f, 255.0f));
  return o;
}
Img toGray(const Img &im) {
  if (im.ch == 1) return im;
  Img o(im.w, im.h);
  for (int y = 0; y < im.h; ++y)
    for (int x = 0; x < im.w; ++x) o.at(x, y) = 0.299f * im.at(x, y, 0) + 0.587f * im.at(x, y, 1) + 0.114f * im.at(x, y, 2);
  return o;
}
Vec3 rgbToLab(double r, double g, double b) {
  auto lin = [](double v) { return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4); };
  auto f = [](double t) { return t > 216.0 / 24389 ? std::cbrt(t) : (24389.0 / 27 * t + 16) / 116; };
  r = lin(r); g = lin(g); b = lin(b);
  const double x = f((0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047);
  const double y = f(0.2126729 * r + 0.7151522 * g + 0.0721750 * b);
  const double z = f((0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883);
  return vec3(116 * y - 16, 500 * (x - y), 200 * (y - z));
}
Vec3 rgbToHsv(double r, double g, double b) {
  const double mx = std::max({r, g, b}), mn = std::min({r, g, b}), c = mx - mn;
  double h = 0;
  if (c > 0) h = mx == r ? (g - b) / c : mx == g ? 2 + (b - r) / c : 4 + (r - g) / c;
  h /= 6;
  return vec3(h < 0 ? h + 1 : h, mx > 0 ? c / mx : 0, mx);
}
Vec3 hsvToRgb(double h, double s, double v) {
  auto f = [&](double n) {
    const double k = std::fmod(n + h * 6, 6.0);
    return v - v * s * std::max(0.0, std::min({k, 4 - k, 1.0}));
  };
  return vec3(f(5), f(3), f(1));
}

std::vector<float> gaussianKernel(double sigma) {
  const int r = std::max(1, int(std::ceil(4 * sigma)));
  std::vector<float> k(size_t(2 * r + 1));
  double s = 0;
  for (int i = -r; i <= r; ++i) s += std::exp(-0.5 * i * i / (sigma * sigma));
  for (int i = -r; i <= r; ++i) k[size_t(i + r)] = float(std::exp(-0.5 * i * i / (sigma * sigma)) / s);
  return k;
}
Img convolveSeparable(const Img &im, const std::vector<float> &kx, const std::vector<float> &ky) {
  const int rx = int(kx.size()) / 2, ry = int(ky.size()) / 2;
  Img a(im.w, im.h, im.ch), b(im.w, im.h, im.ch);
  parallelFor(im.h, [&](int y) {
    for (int x = 0; x < im.w; ++x)
      for (int c = 0; c < im.ch; ++c) {
        float s = 0;
        if (x >= rx && x + rx < im.w) {
          const float *p = &im.d[(size_t(y) * size_t(im.w) + size_t(x - rx)) * size_t(im.ch) + size_t(c)];
          for (int k = 0; k <= 2 * rx; ++k) s += kx[size_t(k)] * p[k * im.ch];
        } else {
          for (int k = -rx; k <= rx; ++k) s += kx[size_t(k + rx)] * im.clamped(x + k, y, c);
        }
        a.at(x, y, c) = s;
      }
  });
  parallelFor(im.h, [&](int y) {
    float *out = &b.d[size_t(y) * size_t(im.w) * size_t(im.ch)];
    for (int k = -ry; k <= ry; ++k) {
      const int yy = std::clamp(y + k, 0, im.h - 1);
      const float *p = &a.d[size_t(yy) * size_t(im.w) * size_t(im.ch)], f = ky[size_t(k + ry)];
      for (int i = 0; i < im.w * im.ch; ++i) out[i] += f * p[i];
    }
  });
  return b;
}
Img gaussian(const Img &im, double sigma) {
  if (sigma <= 0) return im;
  const auto k = gaussianKernel(sigma);
  return convolveSeparable(im, k, k);
}

Img gaussianRecursive(const Img &im, double sigma) {
  // Third-order recursive Gaussian (van Vliet, Young, Verbeek 1998): poles scaled so the variance is exact.
  using C = std::complex<double>;
  const C d0(1.40098, 1.00236);
  const double d2 = 1.85132;
  auto variance = [&](double q) {
    const C a = std::pow(d0, 1 / q);
    const double b = std::pow(d2, 1 / q);
    const C va = 2.0 * a / ((a - 1.0) * (a - 1.0));
    return 2 * va.real() + 2 * b / ((b - 1) * (b - 1));
  };
  double lo = 0.05, hi = 10 * sigma + 1;
  for (int i = 0; i < 100; ++i) {
    const double q = 0.5 * (lo + hi);
    (variance(q) < sigma * sigma ? lo : hi) = q;
  }
  const double q = 0.5 * (lo + hi);
  const C p = std::pow(d0, -1 / q);  // poles inside the unit circle
  const double r = std::pow(d2, -1 / q);
  const double a1 = 2 * p.real() + r, a2 = -(std::norm(p) + 2 * p.real() * r), a3 = std::norm(p) * r;
  const double B = 1 - a1 - a2 - a3;
  const int pad = std::max(8, int(6 * sigma));  // replicate borders far enough for the filter to settle
  auto run = [&](std::vector<double> &v) {
    const int n = int(v.size());
    double x1 = v[0], x2 = v[0], x3 = v[0];
    for (int i = 0; i < n; ++i) {
      const double y = B * v[size_t(i)] + a1 * x1 + a2 * x2 + a3 * x3;
      x3 = x2; x2 = x1; x1 = y;
      v[size_t(i)] = y;
    }
    x1 = x2 = x3 = v[size_t(n - 1)];
    for (int i = n - 1; i >= 0; --i) {
      const double y = B * v[size_t(i)] + a1 * x1 + a2 * x2 + a3 * x3;
      x3 = x2; x2 = x1; x1 = y;
      v[size_t(i)] = y;
    }
  };
  Img o = im;
  auto lines = [&](int count, int len, auto &&ref) {
    parallelFor(count, [&](int i) {
      std::vector<double> v(size_t(len + 2 * pad));
      for (int c = 0; c < im.ch; ++c) {
        for (int k = 0; k < len + 2 * pad; ++k) v[size_t(k)] = ref(i, std::clamp(k - pad, 0, len - 1), c);
        run(v);
        for (int k = 0; k < len; ++k) ref(i, k, c) = float(v[size_t(k + pad)]);
      }
    });
  };
  lines(im.h, im.w, [&](int y, int x, int c) -> float & { return o.at(x, y, c); });
  lines(im.w, im.h, [&](int x, int y, int c) -> float & { return o.at(x, y, c); });
  return o;
}

void gradient(const Img &im, Img &gx, Img &gy) {
  gx = gy = Img(im.w, im.h);
  for (int y = 0; y < im.h; ++y)
    for (int x = 0; x < im.w; ++x) {
      gx.at(x, y) = 0.5f * (im.clamped(x + 1, y) - im.clamped(x - 1, y));
      gy.at(x, y) = 0.5f * (im.clamped(x, y + 1) - im.clamped(x, y - 1));
    }
}
void scharr(const Img &im, Img &gx, Img &gy) {
  const std::vector<float> s{3.0f / 16, 10.0f / 16, 3.0f / 16}, d{-0.5f, 0, 0.5f};
  gx = convolveSeparable(im, d, s);
  gy = convolveSeparable(im, s, d);
}
Img halve(const Img &im) {
  const std::vector<float> k{1 / 16.0f, 4 / 16.0f, 6 / 16.0f, 4 / 16.0f, 1 / 16.0f};
  const Img f = convolveSeparable(im, k, k);
  Img o(std::max(1, (im.w + 1) / 2), std::max(1, (im.h + 1) / 2), im.ch);
  for (int y = 0; y < o.h; ++y)
    for (int x = 0; x < o.w; ++x)
      for (int c = 0; c < im.ch; ++c) o.at(x, y, c) = f.at(2 * x, 2 * y, c);
  return o;
}
std::vector<Img> pyramid(const Img &im, int levels) {
  std::vector<Img> p{im};
  while (int(p.size()) < levels && p.back().w > 8 && p.back().h > 8) p.push_back(halve(p.back()));
  return p;
}
Img medianFilter(const Img &im, int r) {
  Img o(im.w, im.h);
  parallelFor(im.h, [&](int y) {
    std::vector<float> v;
    for (int x = 0; x < im.w; ++x) {
      v.clear();
      for (int j = -r; j <= r; ++j)
        for (int i = -r; i <= r; ++i) v.push_back(im.clamped(x + i, y + j));
      std::nth_element(v.begin(), v.begin() + long(v.size() / 2), v.end());
      o.at(x, y) = v[v.size() / 2];
    }
  });
  return o;
}

float bilinear(const Img &im, double x, double y, int c) {
  const double fx = std::floor(x), fy = std::floor(y);
  auto limit = [](double v, int n) { return v >= -2 ? (v <= n + 1 ? int(v) : n + 1) : -2; };  // NaN lands on -2
  const int ix = limit(fx, im.w), iy = limit(fy, im.h);
  const float a = float(x - fx), b = float(y - fy);
  return (1 - b) * ((1 - a) * im.clamped(ix, iy, c) + a * im.clamped(ix + 1, iy, c)) +
         b * ((1 - a) * im.clamped(ix, iy + 1, c) + a * im.clamped(ix + 1, iy + 1, c));
}
float bicubic(const Img &im, double x, double y, int c) {  // Catmull-Rom
  if (!(x > -4 && y > -4 && x < im.w + 4 && y < im.h + 4)) return bilinear(im, x, y, c);
  const int ix = int(std::floor(x)), iy = int(std::floor(y));
  auto w = [](double t, double k[4]) {
    k[0] = 0.5 * (-t + 2 * t * t - t * t * t);
    k[1] = 0.5 * (2 - 5 * t * t + 3 * t * t * t);
    k[2] = 0.5 * (t + 4 * t * t - 3 * t * t * t);
    k[3] = 0.5 * (-t * t + t * t * t);
  };
  double a[4], b[4], s = 0;
  w(x - ix, a);
  w(y - iy, b);
  for (int j = 0; j < 4; ++j)
    for (int i = 0; i < 4; ++i) s += a[i] * b[j] * double(im.clamped(ix + i - 1, iy + j - 1, c));
  return float(s);
}

Img warpHomography(const Img &im, const Mat3 &H, int w, int h, float fill) {
  const auto pyr = pyramid(im, 8);
  Img o(w, h, im.ch, fill);
  parallelFor(h, [&](int y) {
    for (int x = 0; x < w; ++x) {
      const Vec3 q = H * vec3(x, y, 1);
      if (!(q[2] > 1e-12) && !(q[2] < -1e-12)) continue;
      const double u = q[0] / q[2], v = q[1] / q[2];
      if (!(u >= -0.5 && v >= -0.5 && u <= im.w - 0.5 && v <= im.h - 0.5)) continue;
      // Jacobian of the map gives the pixel footprint; its larger column picks the level.
      const double ux = (H(0, 0) - u * H(2, 0)) / q[2], uy = (H(0, 1) - u * H(2, 1)) / q[2];
      const double vx = (H(1, 0) - v * H(2, 0)) / q[2], vy = (H(1, 1) - v * H(2, 1)) / q[2];
      const double f = std::max(std::hypot(ux, vx), std::hypot(uy, vy));
      const double lod = std::clamp(std::log2(std::max(f, 1e-9)), 0.0, double(pyr.size() - 1));
      const int l = int(lod);
      const float a = float(lod - l);
      for (int c = 0; c < im.ch; ++c) {
        float s = l == 0 ? bicubic(im, u, v, c) : bilinear(pyr[size_t(l)], u / (1 << l), v / (1 << l), c);
        if (a > 1e-3f && size_t(l) + 1 < pyr.size())
          s = (1 - a) * s + a * bilinear(pyr[size_t(l) + 1], u / (2 << l), v / (2 << l), c);
        o.at(x, y, c) = s;
      }
    }
  });
  return o;
}
Img resize(const Img &im, int w, int h) {
  const double sx = double(im.w) / w, sy = double(im.h) / h;
  Mat3 H = diag3(sx, sy, 1);
  H(0, 2) = 0.5 * sx - 0.5;
  H(1, 2) = 0.5 * sy - 0.5;
  return warpHomography(im, H, w, h);
}
Integral::Integral(const Img &im) : w(im.w), h(im.h), s(size_t(im.w + 1) * size_t(im.h + 1), 0.0) {
  for (int y = 0; y < h; ++y) {
    double r = 0;
    for (int x = 0; x < w; ++x) {
      r += double(im.at(x, y));
      s[size_t(y + 1) * size_t(w + 1) + size_t(x + 1)] = s[size_t(y) * size_t(w + 1) + size_t(x + 1)] + r;
    }
  }
}
double Integral::sum(int x0, int y0, int x1, int y1) const {
  auto g = [&](int x, int y) { return s[size_t(std::clamp(y, 0, h)) * size_t(w + 1) + size_t(std::clamp(x, 0, w))]; };
  return g(x1, y1) - g(x0, y1) - g(x1, y0) + g(x0, y0);
}
}  // namespace plx
