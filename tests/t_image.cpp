#include "core/parallel.hpp"
#include "core/rng.hpp"
#include "image/image.hpp"
#include "test.hpp"
#include <algorithm>
#include <cstring>
#include <queue>
#include <set>
using namespace plx;

namespace {
Img randomImg(Rng &g, int w, int h, int ch = 1) {
  Img im(w, h, ch);
  for (float &v : im.d) v = float(g.uniform());
  return im;
}
Img8 randomMask(Rng &g, int w, int h, double p) {
  Img8 m(w, h);
  for (auto &v : m.d) v = g.uniform() < p ? 255 : 0;
  return m;
}
}  // namespace

TEST(zip_round_trip_many_shapes) {
  Rng g(61);
  size_t in = 0, out = 0;
  for (int it = 0; it < 200; ++it) {
    std::vector<uint8_t> v(size_t(it < 20 ? it : g.below(60000)));
    const int kind = it % 5;
    for (size_t i = 0; i < v.size(); ++i)
      v[i] = kind == 0 ? uint8_t(g.next()) : kind == 1 ? 7 : kind == 2 ? uint8_t(i % 13) : kind == 3 ? uint8_t(g.below(3)) : uint8_t(i > 300 ? v[i - 1 - size_t(g.below(2)) * 256] : g.below(40));
    const auto z = zlibCompress(v);
    CHECK(zlibDecompress(z, v.size()) == v);
    in += v.size();
    out += z.size();
    if (!v.empty()) {
      bool threw = false;
      try { zlibDecompress(z, v.size() - 1); } catch (const CodecError &) { threw = true; }
      CHECK(threw);
      auto bad = z;
      bad[bad.size() - 1] ^= 1;
      threw = false;
      try { zlibDecompress(bad, v.size()); } catch (const CodecError &) { threw = true; }
      CHECK(threw);
    }
  }
  NOTE("%zu bytes in, %zu bytes out", in, out);
}
TEST(png_pnm_round_trip) {
  Rng g(62);
  for (int it = 0; it < 60; ++it) {
    const int chs[3] = {1, 3, 4}, ch = chs[it % 3];
    Img8 im{1 + g.below(70), 1 + g.below(70), ch};
    for (size_t i = 0; i < im.d.size(); ++i) im.d[i] = uint8_t(it % 2 ? g.next() : (i / 7) * 3);
    const Img8 r = decodePng(encodePng(im));
    CHECK(r.w == im.w && r.h == im.h && r.ch == ch && r.d == im.d);
    if (ch != 4) {
      const Img8 q = decodePnm(encodePnm(im));
      CHECK(q.w == im.w && q.d == im.d);
    }
  }
}
TEST(filter_gaussian_recursive_and_integral) {
  Rng g(63);
  const Img im = randomImg(g, 90, 70);
  for (double s : {1.5, 3.0, 6.0}) {
    const Img a = gaussian(im, s), b = gaussianRecursive(im, s);
    double e = 0, sd = 0, mean = 0;
    for (float v : a.d) mean += double(v) / double(a.d.size());
    for (size_t i = 0; i < a.d.size(); ++i) {
      e += std::pow(double(a.d[i] - b.d[i]), 2);
      sd += std::pow(double(a.d[i]) - mean, 2);
    }
    NOTE("recursive against truncated FIR, sigma %.1f: relative rms %.4f", s, std::sqrt(e / sd));
    CHECK_LT(std::sqrt(e / sd), 0.12);
  }
  // impulse response variance equals sigma squared
  Img d(201, 1);
  d.at(100, 0) = 1;
  for (double s : {2.0, 5.0, 12.0}) {
    const Img r = gaussianRecursive(d, s);
    double m0 = 0, m2 = 0;
    for (int x = 0; x < 201; ++x) {
      m0 += double(r.at(x, 0));
      m2 += double(r.at(x, 0)) * (x - 100) * (x - 100);
    }
    CHECK_NEAR(m0, 1, 1e-3);
    CHECK_NEAR(m2 / m0, s * s, 0.02 * s * s);
  }
  const Integral I(im);
  for (int it = 0; it < 300; ++it) {
    int x0 = g.below(90), x1 = g.below(91), y0 = g.below(70), y1 = g.below(71);
    if (x0 > x1) std::swap(x0, x1);
    if (y0 > y1) std::swap(y0, y1);
    double s = 0;
    for (int y = y0; y < y1; ++y)
      for (int x = x0; x < x1; ++x) s += double(im.at(x, y));
    CHECK_NEAR(I.sum(x0, y0, x1, y1), s, 1e-6);
  }
}
TEST(warp_homography_accuracy_and_antialiasing) {
  // a smooth function is reproduced; a fine checker averaged by a 6x minification becomes grey
  Img im(200, 160);
  auto f = [](double x, double y) { return 0.5 + 0.2 * std::sin(x * 0.11) + 0.2 * std::cos(y * 0.09 + x * 0.03); };
  for (int y = 0; y < 160; ++y)
    for (int x = 0; x < 200; ++x) im.at(x, y) = float(f(x, y));
  Mat3 H = Mat3::identity();
  H(0, 0) = 0.9; H(0, 1) = 0.15; H(0, 2) = 12; H(1, 0) = -0.1; H(1, 2) = 20; H(2, 0) = 3e-4;
  const Img w = warpHomography(im, H, 150, 120, -1);
  double worst = 0;
  for (int y = 0; y < 120; ++y)
    for (int x = 0; x < 150; ++x) {
      const Vec2 p = dehom(H * vec3(x, y, 1));
      if (p[0] < 3 || p[1] < 3 || p[0] > 196 || p[1] > 156) continue;
      worst = std::max(worst, std::abs(double(w.at(x, y)) - f(p[0], p[1])));
    }
  CHECK_LT(worst, 0.004);
  Img ck(256, 256);
  for (int y = 0; y < 256; ++y)
    for (int x = 0; x < 256; ++x) ck.at(x, y) = float((x + y) & 1);
  const Img s = resize(ck, 40, 40);
  double dev = 0;
  for (int y = 4; y < 36; ++y)
    for (int x = 4; x < 36; ++x) dev = std::max(dev, std::abs(double(s.at(x, y)) - 0.5));
  NOTE("smooth warp error %.4f, minified checker deviation from grey %.4f", worst, dev);
  CHECK_LT(dev, 0.02);
}
TEST(morphology_matches_brute_force) {
  Rng g(64);
  for (int it = 0; it < 20; ++it) {
    const int mw = 30 + g.below(20), mh = 25 + g.below(20);
    const Img8 m = randomMask(g, mw, mh, 0.5);
    const int r = 1 + g.below(4);
    const Img8 e = erode(m, r), d = dilate(m, r);
    for (int y = 0; y < m.h; ++y)
      for (int x = 0; x < m.w; ++x) {
        uint8_t lo = 255, hi = 0;
        for (int j = -r; j <= r; ++j)
          for (int i = -r; i <= r; ++i)
            if (m.inside(x + i, y + j)) {
              lo = std::min(lo, m.at(x + i, y + j));
              hi = std::max(hi, m.at(x + i, y + j));
            }
        CHECK(e.at(x, y) == lo && d.at(x, y) == hi);
      }
  }
}
TEST(distance_transform_matches_brute_force) {
  Rng g(65);
  for (int it = 0; it < 20; ++it) {
    Img8 m = randomMask(g, 24, 18, 0.93);
    if (it == 0) std::fill(m.d.begin(), m.d.end(), uint8_t(0));
    const Img d = distanceTransform(m);
    for (int y = 0; y < 18; ++y)
      for (int x = 0; x < 24; ++x) {
        double b = INFINITY;
        for (int j = 0; j < 18; ++j)
          for (int i = 0; i < 24; ++i)
            if (!m.at(i, j)) b = std::min(b, std::hypot(i - x, j - y));
        CHECK(std::isinf(b) ? std::isinf(d.at(x, y)) : std::abs(double(d.at(x, y)) - b) < 1e-4);
      }
  }
}
TEST(components_match_flood_fill) {
  Rng g(66);
  for (int it = 0; it < 30; ++it) {
    const Img8 m = randomMask(g, 40, 30, 0.5);
    for (bool eight : {false, true}) {
      std::vector<Component> cs;
      const ImgI lab = connectedComponents(m, cs, eight);
      ImgI ref(40, 30);
      int n = 0, area = 0;
      for (int s = 0; s < 1200; ++s) {
        if (!m.d[s] || ref.d[s]) continue;
        ++n;
        std::queue<int> q;
        q.push(s);
        ref.d[s] = n;
        while (!q.empty()) {
          const int i = q.front();
          q.pop();
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
              if (!eight && dx && dy) continue;
              const int x = i % 40 + dx, y = i / 40 + dy;
              if (m.inside(x, y) && m.at(x, y) && !ref.at(x, y)) {
                ref.at(x, y) = n;
                q.push(y * 40 + x);
              }
            }
        }
      }
      CHECK(int(cs.size()) == n);
      CHECK(lab.d == ref.d);
      for (auto &c : cs) area += c.area;
      CHECK(area == int(std::count_if(m.d.begin(), m.d.end(), [](uint8_t v) { return v; })));
    }
  }
}
TEST(canny_and_hough_find_drawn_lines) {
  Rng g(67);
  int found = 0, total = 0;
  double er = 0, et = 0;
  for (int it = 0; it < 20; ++it) {
    const double th = g.uniform(0, M_PI), rho = std::cos(th) * 80 + std::sin(th) * 60 + g.uniform(-25, 25);
    Img im(160, 120);
    for (int y = 0; y < 120; ++y)
      for (int x = 0; x < 160; ++x) {
        const double d = x * std::cos(th) + y * std::sin(th) - rho;
        im.at(x, y) = float(std::clamp(0.5 + d, 0.0, 1.0) * 0.6 + 0.2 + g.normal() * 0.02);
      }
    const auto ls = houghLines(canny(im, 1.4, 0.03, 0.08), 30, 3);
    ++total;
    if (ls.empty()) continue;
    double dt = std::abs(ls[0].theta - th), dr = std::abs(ls[0].rho - rho);
    if (dt > M_PI / 2) {
      dt = M_PI - dt;
      dr = std::abs(ls[0].rho + rho);
    }
    if (dt < 0.03 && dr < 2.5) ++found;
    er = std::max(er, dr);
    et = std::max(et, dt);
  }
  NOTE("%d of %d lines, largest errors %.2f px %.4f rad", found, total, er, et);
  CHECK(found == total);
}
TEST(mser_finds_planted_blobs) {
  Rng g(68);
  Img8 im(160, 120, 1, 200);
  struct B { double x, y, a, b; int level; };
  const std::vector<B> bs{{40, 35, 14, 9, 40}, {110, 40, 11, 11, 90}, {80, 85, 20, 8, 60}};
  for (int y = 0; y < 120; ++y)
    for (int x = 0; x < 160; ++x) {
      int v = 200 + g.below(6);
      for (auto &b : bs)
        if (std::pow((x - b.x) / b.a, 2) + std::pow((y - b.y) / b.b, 2) <= 1) v = b.level + g.below(6);
      im.at(x, y) = uint8_t(v);
    }
  const auto rs = mser(im, 8, 60, 4000, 0.3);
  for (auto &b : bs) {
    bool ok = false;
    for (auto &r : rs) {
      const double want = M_PI * b.a * b.b;
      if (std::hypot(r.cx - b.x, r.cy - b.y) < 1 && std::abs(r.area / want - 1) < 0.05) {
        ok = true;
        // second moments of a filled ellipse are a^2/4 and b^2/4
        CHECK_NEAR(r.cov(0, 0), b.a * b.a / 4, 0.08 * b.a * b.a / 4);
        CHECK_NEAR(r.cov(1, 1), b.b * b.b / 4, 0.1 * b.b * b.b / 4);
      }
    }
    CHECK(ok);
  }
  NOTE("%zu regions reported for 3 blobs", rs.size());
  CHECK(rs.size() < 12);
}
TEST(otsu_splits_two_tones) {
  Rng g(71);
  Img im(80, 60);
  for (int i = 0; i < 4800; ++i) im.d[size_t(i)] = float((i % 3 ? 0.3 : 0.7) + 0.05 * g.normal());
  const double t = otsu(im);
  CHECK(t > 0.42 && t < 0.58);
  const Img8 b = threshold(im, t);
  int wrong = 0;
  for (int i = 0; i < 4800; ++i) wrong += (b.d[size_t(i)] != 0) != (i % 3 == 0);
  CHECK(wrong < 10);
}
TEST(colour_conversions) {
  const Vec3 w = rgbToLab(1, 1, 1), r = rgbToLab(1, 0, 0);
  CHECK_NEAR(w[0], 100, 1e-3);
  CHECK_LT(std::abs(w[1]) + std::abs(w[2]), 0.02);
  CHECK_NEAR(r[0], 53.24, 0.01);  // published sRGB red
  CHECK_NEAR(r[1], 80.09, 0.02);
  CHECK_NEAR(r[2], 67.20, 0.02);
  Rng g(69);
  for (int it = 0; it < 1000; ++it) {
    const double a = g.uniform(), b = g.uniform(), c = g.uniform();
    const Vec3 h = rgbToHsv(a, b, c), q = hsvToRgb(h[0], h[1], h[2]);
    CHECK_LT((q - vec3(a, b, c)).norm(), 1e-12);
  }
}
TEST(threads_do_not_change_results) {
  Rng g(70);
  const Img im = randomImg(g, 120, 90, 3);
  threadLimit() = 1;
  const Img a = gaussian(im, 2), b = gaussianRecursive(im, 3);
  threadLimit() = 4;
  CHECK(gaussian(im, 2).d == a.d);
  CHECK(gaussianRecursive(im, 3).d == b.d);
}
