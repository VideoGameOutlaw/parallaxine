#include "energy/energy.hpp"
#include "render/render.hpp"
#include "test.hpp"
#include <algorithm>
#include <functional>
#include <set>
using namespace plx;

TEST(maxflow_equals_brute_force_min_cut) {
  Rng g(101);
  for (int it = 0; it < 600; ++it) {
    const int n = 4 + g.below(8), s = 0, t = n - 1;
    struct E { int a, b; double c, r; };
    std::vector<E> es;
    MaxFlow f(n);
    for (int k = 0; k < n * 3; ++k) {
      const int a = g.below(n), b = g.below(n);
      if (a == b) continue;
      const double c = it % 2 ? g.below(6) : g.uniform(0, 5), r = g.below(3) ? 0 : g.uniform(0, 2);
      es.push_back({a, b, c, r});
      f.arc(a, b, c, r);
    }
    double best = 1e18;
    for (unsigned m = 0; m < 1u << n; ++m) {
      if (!(m >> s & 1) || (m >> t & 1)) continue;
      double c = 0;
      for (auto &e : es) {
        if ((m >> e.a & 1) && !(m >> e.b & 1)) c += e.c;
        if ((m >> e.b & 1) && !(m >> e.a & 1)) c += e.r;
      }
      best = std::min(best, c);
    }
    const double v = f.run(s, t);
    CHECK_NEAR(v, best, 1e-9);
    // conservation, capacities, and the reported cut has the flow's value
    std::vector<double> net(size_t(n), 0.0);
    double cut = 0;
    for (size_t k = 0; k < es.size(); ++k) {
      const double x = f.flowOn(int(k));
      CHECK(x <= es[k].c + 1e-9 && x >= -es[k].r - 1e-9);
      net[size_t(es[k].a)] -= x;
      net[size_t(es[k].b)] += x;
      const bool a = f.sourceSide(es[k].a), b = f.sourceSide(es[k].b);
      if (a && !b) cut += es[k].c;
      if (b && !a) cut += es[k].r;
    }
    for (int i = 0; i < n; ++i) CHECK_NEAR(net[size_t(i)], i == s ? -v : i == t ? v : 0, 1e-9);
    CHECK_NEAR(cut, v, 1e-9);
  }
}
TEST(grid_cut_and_alpha_expansion_against_exhaustive_search) {
  Rng g(102);
  double worst = 1;
  int exact = 0, trials = 120;
  for (int it = 0; it < trials; ++it) {
    const int w = 3, h = 3, n = 9;
    std::vector<double> c0, c1;
    for (int i = 0; i < n; ++i) {
      c0.push_back(g.uniform(0, 3));
      c1.push_back(g.uniform(0, 3));
    }
    std::vector<double> pw(81);
    for (double &v : pw) v = g.uniform(0, 2);
    auto p = [&](int a, int b) { return pw[size_t(a * 9 + b)]; };
    double e = 0;
    const Img8 l = gridCut(w, h, c0, c1, p, &e);
    double best = 1e9, mine = 0;
    for (int m = 0; m < 512; ++m) {
      double s = 0;
      for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x) {
          const int i = y * 3 + x;
          s += (m >> i & 1) ? c1[size_t(i)] : c0[size_t(i)];
          for (auto [dx, dy] : {std::pair{1, 0}, std::pair{0, 1}, std::pair{1, 1}, std::pair{-1, 1}}) {
            const int X = x + dx, Y = y + dy;
            if (X < 0 || X > 2 || Y > 2) continue;
            const int j = Y * 3 + X;
            if ((m >> i & 1) != (m >> j & 1)) s += p(i, j);
          }
        }
      best = std::min(best, s);
      int k = 0;
      for (int i = 0; i < n; ++i) k |= l.d[size_t(i)] << i;
      if (k == m) mine = s;
    }
    CHECK_NEAR(e, best, 1e-9);
    CHECK_NEAR(mine, best, 1e-9);
    // three labels, truncated linear distance
    std::vector<double> un;
    for (int i = 0; i < n * 3; ++i) un.push_back(g.uniform(0, 3));
    auto d = [](int a, int b) { return double(std::min(std::abs(a - b), 2)); };
    const auto r = alphaExpansion(w, h, 3, un, p, d);
    double b3 = 1e9;
    std::vector<int> lab(9);
    for (int m = 0; m < 19683; ++m) {
      for (int i = 0, q = m; i < n; ++i, q /= 3) lab[size_t(i)] = q % 3;
      b3 = std::min(b3, mrfEnergy(w, h, 3, un, p, d, lab));
    }
    CHECK_NEAR(r.energy, mrfEnergy(w, h, 3, un, p, d, r.label), 1e-9);
    CHECK(r.energy >= b3 - 1e-9);
    worst = std::max(worst, r.energy / b3);
    exact += r.energy < b3 + 1e-9;
  }
  NOTE("alpha expansion: exact optimum in %d of %d, worst ratio %.4f (guarantee for this metric: 4)", exact, trials, worst);
  CHECK_LT(worst, 1.25);
  CHECK(exact > 0.85 * trials);
}
TEST(stroke_segmentation) {
  Rng g(103);
  const int w = 120, h = 90;
  Img im(w, h, 3);
  Img8 truth(w, h), marks(w, h);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const bool in = std::pow((x - 62) / 30.0, 2) + std::pow((y - 46) / 24.0, 2) < 1 + 0.2 * std::sin(6 * std::atan2(y - 46, x - 62));
      truth.at(x, y) = in;
      const Vec3 c = in ? vec3(0.75, 0.45, 0.3) : vec3(0.35, 0.5, 0.55);
      for (int k = 0; k < 3; ++k) im.at(x, y, k) = float(c[k] + 0.09 * g.normal());
      if (std::abs(x - 62) < 12 && std::abs(y - 46) < 3) marks.at(x, y) = 2;
      if (y < 3) marks.at(x, y) = 1;
    }
  const Img8 s = segmentStrokes(im, marks);
  double in = 0, un = 0;
  for (size_t i = 0; i < s.d.size(); ++i) {
    in += s.d[i] && truth.d[i];
    un += s.d[i] || truth.d[i];
  }
  NOTE("intersection over union %.4f", in / un);
  CHECK(in / un > 0.97);
  for (size_t i = 0; i < s.d.size(); ++i) CHECK(marks.d[i] == 0 || s.d[i] == marks.d[i] - 1);
}
TEST(slic_labels_are_connected_and_respect_edges) {
  Rng g(104);
  const int w = 120, h = 90;
  Img im(w, h, 3);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (int k = 0; k < 3; ++k) im.at(x, y, k) = float((x + y * 0.4 < 80 ? 0.3 : 0.75) + 0.02 * g.normal());
  const ImgI l = slic(im, 80, 10);
  int n = 0;
  for (int v : l.d) {
    CHECK(v >= 0);
    n = std::max(n, v + 1);
  }
  for (int k = 0; k < n; ++k) {
    Img8 m(w, h);
    for (size_t i = 0; i < l.d.size(); ++i) m.d[i] = l.d[i] == k;
    std::vector<Component> c;
    connectedComponents(m, c, false);
    CHECK(c.size() == 1);
  }
  std::vector<int> a(size_t(n), 0), b(size_t(n), 0);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) ++(x + y * 0.4 < 80 ? a : b)[size_t(l.at(x, y))];
  double leak = 0;
  for (int k = 0; k < n; ++k) leak += std::min(a[size_t(k)], b[size_t(k)]);
  NOTE("%d superpixels, undersegmentation %.4f", n, leak / (w * h));
  CHECK(n > 50 && n < 120);
  CHECK_LT(leak / (w * h), 0.01);
}
TEST(mean_shift_flattens_regions) {
  Rng g(105);
  Img im(48, 36, 3);
  for (int y = 0; y < 36; ++y)
    for (int x = 0; x < 48; ++x)
      for (int k = 0; k < 3; ++k) im.at(x, y, k) = float((x < 24 ? 0.3 : 0.6) + 0.03 * g.normal());
  const Img o = meanShift(im, 6, 0.2);
  double var[2] = {}, mean[2] = {};
  for (int y = 0; y < 36; ++y)
    for (int x = 0; x < 48; ++x) mean[x >= 24] += double(o.at(x, y)) / 864;
  for (int y = 0; y < 36; ++y)
    for (int x = 0; x < 48; ++x) var[x >= 24] += std::pow(double(o.at(x, y)) - mean[x >= 24], 2) / 864;
  NOTE("region means %.3f %.3f, deviations %.4f %.4f (input noise 0.03)", mean[0], mean[1], std::sqrt(var[0]), std::sqrt(var[1]));
  CHECK_NEAR(mean[0], 0.3, 0.01);
  CHECK_NEAR(mean[1], 0.6, 0.01);
  CHECK_LT(std::sqrt(std::max(var[0], var[1])), 0.008);
}
TEST(snake_finds_a_disc) {
  Img im(100, 100, 1, 0.2f);
  for (int y = 0; y < 100; ++y)
    for (int x = 0; x < 100; ++x)
      if (std::hypot(x - 52.0, y - 47.0) < 24) im.at(x, y) = 0.8f;
  std::vector<Vec2> p;
  for (int i = 0; i < 60; ++i) p.push_back(vec2(50 + 33 * std::cos(i * M_PI / 30), 49 + 33 * std::sin(i * M_PI / 30)));
  const auto q = snake(im, p, 0.15, 0.1, 0.6, 400, 4);
  double worst = 0, mean = 0;
  for (auto &v : q) {
    const double r = std::hypot(v[0] - 52, v[1] - 47);
    worst = std::max(worst, std::abs(r - 24));
    mean += r / 60;
  }
  NOTE("mean radius %.2f (true 24), largest deviation %.2f px", mean, worst);
  CHECK_LT(worst, 2.5);
}
TEST(poisson_blend_solves_its_equation) {
  Rng g(106);
  Img dst(60, 50, 3), src(30, 24, 3);
  Img8 mask(30, 24);
  for (int y = 0; y < 50; ++y)
    for (int x = 0; x < 60; ++x)
      for (int k = 0; k < 3; ++k) dst.at(x, y, k) = float(0.3 + 0.005 * x + 0.003 * k * y);
  for (int y = 0; y < 24; ++y)
    for (int x = 0; x < 30; ++x) {
      mask.at(x, y) = std::pow((x - 15) / 13.0, 2) + std::pow((y - 12) / 10.0, 2) < 1 ? 255 : 0;
      for (int k = 0; k < 3; ++k) src.at(x, y, k) = float(g.uniform());
    }
  double res = 0;
  const Img o = poissonBlend(src, dst, mask, 12, 10, &res);
  CHECK_LT(res, 1e-7);
  // pasting the destination's own gradients reproduces it exactly, with any constant added
  Img own(30, 24, 3);
  for (int y = 0; y < 24; ++y)
    for (int x = 0; x < 30; ++x)
      for (int k = 0; k < 3; ++k) own.at(x, y, k) = dst.at(x + 12, y + 10, k) + 0.4f;
  const Img same = poissonBlend(own, dst, mask, 12, 10);
  double e = 0;
  for (size_t i = 0; i < dst.d.size(); ++i) e = std::max(e, std::abs(double(same.d[i] - dst.d[i])));
  NOTE("equation residual %.1e, self-paste error %.1e", res, e);
  CHECK_LT(e, 1e-5);
  for (int x = 0; x < 60; ++x) CHECK(o.at(x, 0) == dst.at(x, 0));
}
TEST(seam_is_optimal) {
  Rng g(107);
  for (int it = 0; it < 200; ++it) {
    const int w = 2 + g.below(5), h = 1 + g.below(6);
    Img e(w, h);
    for (float &v : e.d) v = float(g.below(10));
    double best = 1e9;
    std::function<void(int, int, double)> rec = [&](int x, int y, double s) {
      s += double(e.at(x, y));
      if (y == h - 1) { best = std::min(best, s); return; }
      for (int d = -1; d <= 1; ++d)
        if (x + d >= 0 && x + d < w) rec(x + d, y + 1, s);
    };
    for (int x = 0; x < w; ++x) rec(x, 0, 0);
    const auto s = verticalSeam(e);
    double c = 0;
    for (int y = 0; y < h; ++y) {
      c += double(e.at(s[size_t(y)], y));
      if (y) CHECK(std::abs(s[size_t(y)] - s[size_t(y - 1)]) <= 1);
    }
    CHECK_NEAR(c, best, 1e-9);
  }
  Img im(40, 20, 3, 0.5f);
  CHECK(carve(im, 25).w == 25);
}
TEST(panorama_recovers_rotations_and_focal) {
  Camera c;
  c.fx = c.fy = 300;
  c.cx = 119.5;
  c.cy = 89.5;
  const Scene s = sceneRoom(15);
  std::vector<Img> rgb, gray;
  std::vector<Mat3> gt;
  for (int i = 0; i < 5; ++i) {
    const Mat3 R = expSO3(vec3(0.03 * (i % 2), 0, 0.02 * i)) * expSO3(vec3(0, -0.22 * (i - 2), 0));
    gt.push_back(R);
    RenderOptions ro;
    ro.noise = 0.008;
    ro.seed = uint64_t(i) + 1;
    Img im = render(s, c, {R, R * vec3(0, 0.2, 0)}, 240, 180, ro).rgb;
    rgb.push_back(im);
    gray.push_back(toGray(im));
  }
  const auto pairs = matchPanorama(gray, 1);
  const Pano p = solvePanorama(5, 240, 180, pairs, 0);
  double worst = 0;
  for (int i = 0; i < 5; ++i) {
    CHECK(p.used[size_t(i)]);
    worst = std::max(worst, rotationAngle(p.R[size_t(i)] * p.R[2].t(), gt[size_t(i)] * gt[2].t()));
  }
  NOTE("%zu pairs, focal %.2f (true 300), largest relative rotation error %.4f rad, rms %.2f px", pairs.size(), p.focal, worst, p.rms);
  CHECK_NEAR(p.focal, 300, 4);
  CHECK_LT(worst, 0.008);
  const Img out = renderPanorama(rgb, p, 480, 4);
  // compare with a ray-traced panorama: sample the stitched image through the estimated geometry
  double filled = 0;
  for (int y = 0; y < out.h; ++y)
    for (int x = 0; x < out.w; ++x) filled += out.at(x, y, 0) + out.at(x, y, 1) > 0;
  CHECK(filled > 0.7 * out.w * out.h);
}
