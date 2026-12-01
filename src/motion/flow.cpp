// TV-L1 optical flow (Zach, Pock and Bischof 2007), coarse to fine, with median filtering of each warp.
#include "core/parallel.hpp"
#include "motion/motion.hpp"
#include <algorithm>

namespace plx {
namespace {
Img upsampleFlow(const Img &f, int w, int h) {
  Img o(w, h, 2);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (int c = 0; c < 2; ++c) o.at(x, y, c) = 2 * bilinear(f, x * 0.5, y * 0.5, c);
  return o;
}
// Starting threads costs more than a pass over a small image.
template <class F> void rows(int w, int h, F &&f) {
  if (w * h > 60000) {
    parallelFor(h, f);
  } else {
    for (int y = 0; y < h; ++y) f(y);
  }
}
Img channel(const Img &f, int c) {
  Img o(f.w, f.h);
  for (int y = 0; y < f.h; ++y)
    for (int x = 0; x < f.w; ++x) o.at(x, y) = f.at(x, y, c);
  return o;
}
}  // namespace

Img tvl1Flow(const Img &a0, const Img &b0, const FlowOptions &o) {
  const auto pa = pyramid(a0, o.levels), pb = pyramid(b0, o.levels);
  Img u(pa.back().w, pa.back().h, 2);
  for (int l = int(pa.size()) - 1; l >= 0; --l) {
    const Img &A = pa[size_t(l)], &B = pb[size_t(l)];
    const int w = A.w, h = A.h;
    if (l < int(pa.size()) - 1) u = upsampleFlow(u, w, h);
    Img bx, by;
    gradient(B, bx, by);
    Img p[2] = {Img(w, h, 2), Img(w, h, 2)};  // dual variables of the two components
    for (int warp = 0; warp < o.warps; ++warp) {
      Img u0(w, h, 2);
      for (int c = 0; c < 2; ++c) {
        const Img m = medianFilter(channel(u, c), 2);
        for (int y = 0; y < h; ++y)
          for (int x = 0; x < w; ++x) u0.at(x, y, c) = m.at(x, y);
      }
      u = u0;
      Img gx(w, h), gy(w, h), rc(w, h);
      rows(w, h, [&](int y) {
        for (int x = 0; x < w; ++x) {
          const double X = x + double(u0.at(x, y, 0)), Y = y + double(u0.at(x, y, 1));
          if (X < 0 || Y < 0 || X > w - 1 || Y > h - 1) continue;  // no data term outside
          gx.at(x, y) = bicubic(bx, X, Y);
          gy.at(x, y) = bicubic(by, X, Y);
          rc.at(x, y) = bicubic(B, X, Y) - A.at(x, y) - gx.at(x, y) * u0.at(x, y, 0) - gy.at(x, y) * u0.at(x, y, 1);
        }
      });
      Img v = u;
      const float lt = float(o.lambda * o.theta), th = float(o.theta), st = float(o.tau / o.theta);
      for (int it = 0; it < o.iterations; ++it) {
        rows(w, h, [&](int y) {  // thresholding step
          for (int x = 0; x < w; ++x) {
            const float g2 = gx.at(x, y) * gx.at(x, y) + gy.at(x, y) * gy.at(x, y);
            const float r = rc.at(x, y) + gx.at(x, y) * u.at(x, y, 0) + gy.at(x, y) * u.at(x, y, 1);
            float f = 0;
            if (r < -lt * g2) f = lt;
            else if (r > lt * g2) f = -lt;
            else if (g2 > 1e-9f) f = -r / g2;
            v.at(x, y, 0) = u.at(x, y, 0) + f * gx.at(x, y);
            v.at(x, y, 1) = u.at(x, y, 1) + f * gy.at(x, y);
          }
        });
        for (int c = 0; c < 2; ++c) {
          rows(w, h, [&](int y) {  // primal: u = v + theta div p
            for (int x = 0; x < w; ++x) {
              const float dx = (x + 1 < w ? p[c].at(x, y, 0) : 0) - (x ? p[c].at(x - 1, y, 0) : 0);
              const float dy = (y + 1 < h ? p[c].at(x, y, 1) : 0) - (y ? p[c].at(x, y - 1, 1) : 0);
              u.at(x, y, c) = v.at(x, y, c) + th * (dx + dy);
            }
          });
          rows(w, h, [&](int y) {  // dual ascent with reprojection
            for (int x = 0; x < w; ++x) {
              const float ux = x + 1 < w ? u.at(x + 1, y, c) - u.at(x, y, c) : 0;
              const float uy = y + 1 < h ? u.at(x, y + 1, c) - u.at(x, y, c) : 0;
              const float n = 1 + st * std::sqrt(ux * ux + uy * uy);
              p[c].at(x, y, 0) = (p[c].at(x, y, 0) + st * ux) / n;
              p[c].at(x, y, 1) = (p[c].at(x, y, 1) + st * uy) / n;
            }
          });
        }
      }
    }
  }
  return u;
}

double endpointError(const Img &f, const Img &t, const Img8 &mask, double *bad1) {
  double s = 0, b = 0, n = 0;
  for (int y = 0; y < f.h; ++y)
    for (int x = 0; x < f.w; ++x) {
      if (!mask.at(x, y)) continue;
      const double e = std::hypot(double(f.at(x, y, 0) - t.at(x, y, 0)), double(f.at(x, y, 1) - t.at(x, y, 1)));
      s += e;
      b += e > 1;
      ++n;
    }
  if (bad1) *bad1 = n > 0 ? b / n : 0;
  return n > 0 ? s / n : 0;
}
}  // namespace plx
