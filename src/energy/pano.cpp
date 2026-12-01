// Panoramas: pairwise homographies, bundle-adjusted rotations with a shared focal length, multiband blending.
#include "core/parallel.hpp"
#include "energy/energy.hpp"
#include "features/features.hpp"
#include "geom/geom.hpp"
#include <algorithm>

namespace plx {

std::vector<PanoPair> matchPanorama(const std::vector<Img> &gray, uint64_t seed) {
  std::vector<std::vector<Keypoint>> kp(gray.size());
  std::vector<std::vector<Desc>> de(gray.size());
  DogParams dp;
  dp.maxCount = 700;
  for (size_t i = 0; i < gray.size(); ++i) detectDog(gray[i], dp, kp[i], de[i]);
  std::vector<PanoPair> out;
  for (int a = 0; a < int(gray.size()); ++a)
    for (int b = a + 1; b < int(gray.size()); ++b) {
      const auto m = matchDesc(de[size_t(a)], de[size_t(b)], 0.8, true, seed);
      if (m.size() < 12) continue;
      Pts2 p, q;
      for (auto &e : m) {
        p.push_back(vec2(kp[size_t(a)][size_t(e.a)].x, kp[size_t(a)][size_t(e.a)].y));
        q.push_back(vec2(kp[size_t(b)][size_t(e.b)].x, kp[size_t(b)][size_t(e.b)].y));
      }
      RansacOptions o;
      o.threshold = 2.5;
      o.seed = seed + uint64_t(a * 64 + b);
      o.maxIterations = 3000;
      const auto r = ransacHomography(p, q, o);
      // Brown and Lowe: accept when the inliers exceed what chance predicts for this many matches
      if (!r.ok || r.inliers < 8 + 0.3 * double(m.size())) continue;
      PanoPair pr{a, b, {}, {}};
      for (size_t i = 0; i < m.size(); ++i)
        if (r.inlier[i]) {
          pr.pa.push_back(p[i]);
          pr.pb.push_back(q[i]);
        }
      out.push_back(std::move(pr));
    }
  return out;
}

Pano solvePanorama(int n, int w, int h, const std::vector<PanoPair> &pairs, double f0) {
  Pano P;
  P.R.assign(size_t(n), Mat3::identity());
  P.used.assign(size_t(n), 0);
  if (pairs.empty()) return P;
  const double cx = (w - 1) / 2.0, cy = (h - 1) / 2.0;
  auto ray = [&](const Vec2 &p, double f) { return normalized(vec3((p[0] - cx) / f, (p[1] - cy) / f, 1)); };
  // the starting focal length is the guess or the best of a small scan on the strongest pair
  size_t s = 0;
  for (size_t i = 1; i < pairs.size(); ++i)
    if (pairs[i].pa.size() > pairs[s].pa.size()) s = i;
  auto pairRot = [&](const PanoPair &p, double f, double &e) {
    Pts3 a, b;
    for (size_t i = 0; i < p.pa.size(); ++i) {
      a.push_back(ray(p.pa[i], f));
      b.push_back(ray(p.pb[i], f));
    }
    const Mat3 R = wahba(a, b);
    e = 0;
    for (size_t i = 0; i < a.size(); ++i) e += (R * a[i] - b[i]).norm() * f;
    return R;
  };
  double f = f0;
  if (f <= 0) {
    double be = 1e300;
    for (double k = 0.4; k < 4; k *= 1.08) {
      double e;
      pairRot(pairs[s], k * w, e);
      if (e < be) {
        be = e;
        f = k * w;
      }
    }
  }
  P.used[size_t(pairs[s].a)] = 1;
  for (bool grew = true; grew;) {
    grew = false;
    const PanoPair *best = nullptr;
    for (auto &p : pairs)
      if (P.used[size_t(p.a)] != P.used[size_t(p.b)] && (!best || p.pa.size() > best->pa.size())) best = &p;
    if (best) {
      double e;
      const Mat3 R = pairRot(*best, f, e);
      if (P.used[size_t(best->a)])
        P.R[size_t(best->b)] = R * P.R[size_t(best->a)];
      else
        P.R[size_t(best->a)] = R.t() * P.R[size_t(best->b)];
      P.used[size_t(best->a)] = P.used[size_t(best->b)] = 1;
      grew = true;
    }
  }
  // Levenberg-Marquardt over rotations (image 0 of the tree held) and log focal, symmetric transfer error, Huber
  const int nv = 3 * n + 1;
  auto residual = [&](const std::vector<Mat3> &R, double ff, const PanoPair &p, size_t i, int dir) {
    const Vec3 d = dir ? R[size_t(p.a)] * (R[size_t(p.b)].t() * ray(p.pb[i], ff)) : R[size_t(p.b)] * (R[size_t(p.a)].t() * ray(p.pa[i], ff));
    const Vec2 u = vec2(ff * d[0] / d[2] + cx, ff * d[1] / d[2] + cy);
    return u - (dir ? p.pa[i] : p.pb[i]);
  };
  auto total = [&](const std::vector<Mat3> &R, double ff) {
    double c = 0;
    for (auto &p : pairs) {
      if (!P.used[size_t(p.a)] || !P.used[size_t(p.b)]) continue;
      for (size_t i = 0; i < p.pa.size(); ++i)
        for (int d = 0; d < 2; ++d) {
          const double e = residual(R, ff, p, i, d).norm();
          c += e < 2 ? e * e : 4 * e - 4;
        }
    }
    return c;
  };
  double cost = total(P.R, f), lam = 1e-3;
  for (int it = 0; it < 40; ++it) {
    MatX A(nv, nv);
    VecX g(size_t(nv), 0.0);
    for (auto &p : pairs) {
      if (!P.used[size_t(p.a)] || !P.used[size_t(p.b)]) continue;
      for (size_t i = 0; i < p.pa.size(); ++i)
        for (int dir = 0; dir < 2; ++dir) {
          const Vec2 r0 = residual(P.R, f, p, i, dir);
          const double w1 = r0.norm() < 2 ? 1 : 2 / r0.norm(), eps = 1e-6;
          int var[7];
          Vec2 J[7];
          for (int k = 0; k < 7; ++k) {
            auto R = std::vector<Mat3>{P.R[size_t(p.a)], P.R[size_t(p.b)]};
            PanoPair one{0, 1, {p.pa[i]}, {p.pb[i]}};
            Vec3 e;
            double ff = f;
            if (k < 6) {
              e[k % 3] = eps;
              R[size_t(k / 3)] = expSO3(e) * R[size_t(k / 3)];
              var[k] = 3 * (k < 3 ? p.a : p.b) + k % 3;
            } else {
              ff = f * std::exp(eps);
              var[k] = nv - 1;
            }
            J[k] = (residual(R, ff, one, 0, dir) - r0) / eps;
          }
          for (int a = 0; a < 7; ++a) {
            g[size_t(var[a])] -= w1 * J[a].dot(r0);
            for (int b = 0; b < 7; ++b) A(var[a], var[b]) += w1 * J[a].dot(J[b]);
          }
        }
    }
    bool ok = false;
    double drop = 0;
    for (int tries = 0; tries < 8 && !ok; ++tries) {
      MatX B = A;
      for (int k = 0; k < nv; ++k) B(k, k) += lam * A(k, k) + 1e-6;
      for (int k = 0; k < 3; ++k) B(3 * pairs[s].a + k, 3 * pairs[s].a + k) += 1e12;  // gauge
      VecX d;
      if (solveCholesky(B, g, d)) {
        auto R = P.R;
        for (int i = 0; i < n; ++i) R[size_t(i)] = expSO3(vec3(d[size_t(3 * i)], d[size_t(3 * i + 1)], d[size_t(3 * i + 2)])) * R[size_t(i)];
        const double ff = f * std::exp(std::clamp(d[size_t(nv - 1)], -0.5, 0.5)), c = total(R, ff);
        if (c < cost) {
          ok = true;
          drop = (cost - c) / cost;
          P.R = R;
          f = ff;
          cost = c;
          lam = std::max(1e-9, lam * 0.2);
        }
      }
      if (!ok) lam *= 10;
    }
    if (!ok || drop < 1e-10) break;
  }
  P.focal = f;
  double ss = 0;
  int m = 0;
  for (auto &p : pairs) {
    if (!P.used[size_t(p.a)] || !P.used[size_t(p.b)]) continue;
    for (size_t i = 0; i < p.pa.size(); ++i) {
      const Vec2 r = residual(P.R, f, p, i, 0);
      ss += r.dot(r);
      ++m;
    }
  }
  P.rms = m ? std::sqrt(ss / m) : 0;
  return P;
}

namespace {
Img expand(const Img &im, int w, int h) {
  Img o(w, h, im.ch);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (int c = 0; c < im.ch; ++c) o.at(x, y, c) = bilinear(im, x * 0.5, y * 0.5, c);
  return o;
}
}  // namespace

Img renderPanorama(const std::vector<Img> &rgb, const Pano &P, int width, int bands) {
  // longitude and latitude bounds in the frame of the middle camera
  Mat3 mean;
  for (size_t i = 0; i < rgb.size(); ++i)
    if (P.used[i]) mean += P.R[i];
  const Mat3 M = nearestRotation(mean);
  const int iw = rgb[0].w, ih = rgb[0].h;
  const double cx = (iw - 1) / 2.0, cy = (ih - 1) / 2.0, f = P.focal;
  double lo[2] = {1e9, 1e9}, hi[2] = {-1e9, -1e9};
  for (size_t i = 0; i < rgb.size(); ++i) {
    if (!P.used[i]) continue;
    for (int k = 0; k <= 40; ++k)
      for (int e = 0; e < 4; ++e) {
        const double s = k / 40.0, x = e == 0 ? 0 : e == 1 ? iw - 1 : s * (iw - 1), y = e == 2 ? 0 : e == 3 ? ih - 1 : s * (ih - 1);
        const Vec3 d = M * (P.R[i].t() * normalized(vec3((x - cx) / f, (y - cy) / f, 1)));
        const double lon = std::atan2(d[0], d[2]), lat = std::asin(std::clamp(d[1], -1.0, 1.0));
        lo[0] = std::min(lo[0], lon); hi[0] = std::max(hi[0], lon);
        lo[1] = std::min(lo[1], lat); hi[1] = std::max(hi[1], lat);
      }
  }
  const int w = width, h = std::clamp(int(width * (hi[1] - lo[1]) / (hi[0] - lo[0])), 1, 4 * width);
  const size_t n = rgb.size();
  std::vector<Img> warped(n), weight(n);
  for (size_t i = 0; i < n; ++i) {
    warped[i] = Img(w, h, 3);
    weight[i] = Img(w, h);
    if (!P.used[i]) continue;
    parallelFor(h, [&](int y) {
      for (int x = 0; x < w; ++x) {
        const double lon = lo[0] + (x + 0.5) / w * (hi[0] - lo[0]), lat = lo[1] + (y + 0.5) / h * (hi[1] - lo[1]);
        const Vec3 d = P.R[i] * (M.t() * vec3(std::cos(lat) * std::sin(lon), std::sin(lat), std::cos(lat) * std::cos(lon)));
        if (d[2] < 0.05) continue;
        const double u = f * d[0] / d[2] + cx, v = f * d[1] / d[2] + cy;
        const bool in = u >= 0 && v >= 0 && u <= iw - 1 && v <= ih - 1;
        // border colours continue outside so that the coarse bands see no edge
        for (int c = 0; c < 3; ++c) warped[i].at(x, y, c) = bilinear(rgb[i], std::clamp(u, 0.0, iw - 1.0), std::clamp(v, 0.0, ih - 1.0), std::min(c, rgb[i].ch - 1));
        if (in) weight[i].at(x, y) = float((1 - std::abs(2 * u / (iw - 1) - 1)) * (1 - std::abs(2 * v / (ih - 1) - 1)) + 1e-4);
      }
    });
  }
  Img8 covered(w, h);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {  // winner-take-all masks
      size_t b = 0;
      for (size_t i = 1; i < n; ++i)
        if (weight[i].at(x, y) > weight[b].at(x, y)) b = i;
      covered.at(x, y) = weight[b].at(x, y) > 0;
      for (size_t i = 0; i < n; ++i) weight[i].at(x, y) = i == b && covered.at(x, y) ? 1.0f : 0.0f;
    }
  std::vector<Img> acc, wacc;
  for (size_t i = 0; i < n; ++i) {
    const auto pc = pyramid(warped[i], bands), pw = pyramid(weight[i], bands);
    for (size_t l = 0; l < pc.size(); ++l) {
      Img band = pc[l];
      if (l + 1 < pc.size()) {
        const Img up = expand(pc[l + 1], band.w, band.h);
        for (size_t k = 0; k < band.d.size(); ++k) band.d[k] -= up.d[k];
      }
      if (acc.size() <= l) {
        acc.emplace_back(band.w, band.h, 3);
        wacc.emplace_back(band.w, band.h);
      }
      for (int y = 0; y < band.h; ++y)
        for (int x = 0; x < band.w; ++x) {
          const float q = pw[l].at(x, y);
          wacc[l].at(x, y) += q;
          for (int c = 0; c < 3; ++c) acc[l].at(x, y, c) += q * band.at(x, y, c);
        }
    }
  }
  Img out;
  for (size_t l = acc.size(); l-- > 0;) {
    for (int y = 0; y < acc[l].h; ++y)
      for (int x = 0; x < acc[l].w; ++x)
        for (int c = 0; c < 3; ++c) acc[l].at(x, y, c) /= std::max(wacc[l].at(x, y), 1e-6f);
    if (out.w == 0) {
      out = acc[l];
      continue;
    }
    out = expand(out, acc[l].w, acc[l].h);
    for (size_t k = 0; k < out.d.size(); ++k) out.d[k] += acc[l].d[k];
  }
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (int c = 0; c < 3; ++c) out.at(x, y, c) = covered.at(x, y) ? std::clamp(out.at(x, y, c), 0.0f, 1.0f) : 0.0f;
  return out;
}
}  // namespace plx
