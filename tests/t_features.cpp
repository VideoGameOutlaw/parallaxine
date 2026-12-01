#include "features/features.hpp"
#include "geom/geom.hpp"
#include "render/render.hpp"
#include "test.hpp"
#include <algorithm>
using namespace plx;

TEST(kd_forest_exact_equals_linear_scan) {
  Rng g(71);
  for (int dim : {2, 3, 16}) {
    std::vector<float> data;
    const int n = 3000;
    for (int i = 0; i < n * dim; ++i) data.push_back(float(g.normal()));
    for (int i = 0; i < 50 * dim; ++i) data.push_back(data[size_t(i)]);  // duplicates
    const KdForest t(data, dim, 4, 1);
    for (int q = 0; q < 300; ++q) {
      std::vector<float> x;
      for (int d = 0; d < dim; ++d) x.push_back(float(g.normal() * 1.2));
      const auto h = t.knn(x.data(), 5, 0);
      std::vector<std::pair<float, int>> all;
      for (int i = 0; i < n + 50; ++i) {
        float s = 0;
        for (int d = 0; d < dim; ++d) s += (data[size_t(i * dim + d)] - x[size_t(d)]) * (data[size_t(i * dim + d)] - x[size_t(d)]);
        all.push_back({s, i});
      }
      std::sort(all.begin(), all.end());
      CHECK(h.size() == 5);
      for (size_t k = 0; k < h.size(); ++k) CHECK(h[k].id == all[k].second && h[k].d2 == all[k].first);
    }
  }
}
TEST(approximate_matching_recall) {
  Rng g(72);
  const int n = 4000, dim = 128;
  std::vector<float> data;
  for (int i = 0; i < n; ++i) {
    const int c = i % 60;  // clustered, like real descriptors
    Rng cg{uint64_t(c) + 5};
    for (int d = 0; d < dim; ++d) data.push_back(float(cg.normal() + 0.4 * g.normal()));
  }
  const KdForest t(data, dim, 4, 3);
  int hit[3] = {}, k = 0;
  const int budget[3] = {50, 200, 800};
  for (int b : budget) {
    Rng q(73);
    for (int it = 0; it < 300; ++it) {
      const int id = q.below(n);
      std::vector<float> x(data.begin() + id * dim, data.begin() + (id + 1) * dim);
      for (float &v : x) v += float(0.2 * q.normal());
      const auto a = t.knn(x.data(), 1, b), e = t.knn(x.data(), 1, 0);
      hit[k] += a[0].id == e[0].id;
    }
    ++k;
  }
  std::vector<Bits> bits(5000);
  for (auto &b : bits)
    for (auto &v : b) v = g.next();
  const Lsh lsh(bits, 8, 14, 1);
  int lh = 0;
  for (int it = 0; it < 500; ++it) {
    const int id = g.below(5000);
    Bits q = bits[size_t(id)];
    for (int f = 0; f < 25; ++f) q[size_t(g.below(4))] ^= 1ull << g.below(64);
    const auto h = lsh.knn(q, 1, 1);
    lh += !h.empty() && h[0].id == id;
  }
  NOTE("KD forest recall at 50/200/800 checks: %.3f %.3f %.3f; LSH recall with 25 flipped bits %.3f", hit[0] / 300.0, hit[1] / 300.0, hit[2] / 300.0, lh / 500.0);
  CHECK(hit[2] >= 285);
  CHECK(hit[2] >= hit[0]);
  CHECK(lh >= 470);
}
TEST(corner_subpixel_accuracy) {
  // corners of a rotated, antialiased quadrant pattern at known subpixel positions
  Rng g(74);
  double se = 0, sh = 0;
  int n = 0;
  for (int it = 0; it < 100; ++it) {
    const double cx = 20 + g.uniform(), cy = 20 + g.uniform(), a = g.uniform(0.2, 1.3);
    Img im(41, 41);
    for (int y = 0; y < 41; ++y)
      for (int x = 0; x < 41; ++x) {
        double s = 0;
        for (int j = 0; j < 8; ++j)
          for (int i = 0; i < 8; ++i) {
            const double u = x + (i + 0.5) / 8 - 0.5 - cx, v = y + (j + 0.5) / 8 - 0.5 - cy;
            s += (std::cos(a) * u + std::sin(a) * v > 0) == (-std::sin(a) * u + std::cos(a) * v > 0);
          }
        im.at(x, y) = float(0.2 + 0.6 * s / 64 + 0.01 * g.normal());
      }
    const auto c = harris(im, 1.5, 0.2, 3, 5);
    CHECK(!c.empty());
    if (c.empty()) continue;
    double x = c[0].x, y = c[0].y;
    sh += std::pow(x - cx, 2) + std::pow(y - cy, 2);
    CHECK(refineCorner(im, x, y, 5));
    se += std::pow(x - cx, 2) + std::pow(y - cy, 2);
    ++n;
  }
  NOTE("rms corner error: response peak %.3f px, refined %.3f px", std::sqrt(sh / n), std::sqrt(se / n));
  CHECK_LT(std::sqrt(se / n), 0.05);
  Img flat(40, 40, 1, 0.5f);
  CHECK(fast9(flat, 0.02, 2).empty());
  double x = 20, y = 20;
  CHECK(!refineCorner(flat, x, y, 5));
}
TEST(descriptors_survive_rotation_scale_and_light) {
  const Camera cam;
  RenderOptions ro;
  ro.samples = 2;
  const Img im = toGray(render(sceneRoom(3), cam, lookAt(vec3(0, -0.2, 0), vec3(0, 0.2, 4)), 320, 240, ro).rgb);
  std::vector<Keypoint> ka, kb;
  std::vector<Desc> da, db;
  std::vector<Keypoint> oa, ob;
  std::vector<Bits> ba, bb;
  DogParams p;
  detectDog(im, p, ka, da);
  detectOrb(im, 6, 600, oa, ba);
  NOTE("%zu DoG keypoints, %zu binary keypoints", ka.size(), oa.size());
  CHECK(ka.size() > 200);
  Rng g(75);
  for (double scale : {1.0, 0.7, 1.4}) {
    const double a = scale == 1.0 ? 0.6 : g.uniform(-1, 1);
    Mat3 S = Mat3::identity();  // dst -> src: rotate about the centre, scale
    const double c = std::cos(a) / scale, s = std::sin(a) / scale;
    S(0, 0) = c; S(0, 1) = -s; S(1, 0) = s; S(1, 1) = c;
    S(0, 2) = 160 - c * 160 + s * 120;
    S(1, 2) = 120 - s * 160 - c * 120;
    Img w = warpHomography(im, S, 320, 240, 0.5f);
    for (float &v : w.d) v = float(0.1 + 0.75 * std::pow(double(std::clamp(v, 0.0f, 1.0f)), 1.2) + 0.01 * g.normal());
    detectDog(w, p, kb, db);
    detectOrb(w, 6, 600, ob, bb);
    auto score = [&](const std::vector<Match> &m, const std::vector<Keypoint> &x, const std::vector<Keypoint> &y, double tol) {
      int good = 0;
      for (auto &e : m) {
        const Vec2 q = dehom(S * vec3(y[size_t(e.b)].x, y[size_t(e.b)].y, 1));
        good += std::hypot(q[0] - x[size_t(e.a)].x, q[1] - x[size_t(e.a)].y) < tol;
      }
      return good;
    };
    const auto md = matchDesc(da, db, 0.8, true, 1);
    const auto mo = matchBits(ba, bb, 0.85, 64, true, 1);
    const int gd = score(md, ka, kb, 2.5), go = score(mo, oa, ob, 3.5);
    NOTE("scale %.1f rotation %.2f: DoG %d of %zu correct, binary %d of %zu correct", scale, a, gd, md.size(), go, mo.size());
    CHECK(gd > 50 && gd > 0.9 * double(md.size()));
    CHECK(go > 20 && go > 0.7 * double(mo.size()));
  }
}
