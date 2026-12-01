// Wall-clock timings of the main routines on rendered input. One warm-up, then the median of five runs.
#include "core/parallel.hpp"
#include "dense/dense.hpp"
#include "energy/energy.hpp"
#include "features/features.hpp"
#include "geom/geom.hpp"
#include "motion/motion.hpp"
#include "render/render.hpp"
#include "sfm/sfm.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
using namespace plx;

namespace {
template <class F> void bench(const char *name, int inner, F &&f) {
  std::vector<double> t;
  for (int k = 0; k < 6; ++k) {
    const auto a = std::chrono::steady_clock::now();
    for (int i = 0; i < inner; ++i) f(i);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / inner;
    if (k) t.push_back(ms);
  }
  std::sort(t.begin(), t.end());
  if (t[2] < 0.1) std::printf("%-44s %10.2f us\n", name, t[2] * 1000);
  else std::printf("%-44s %10.2f ms\n", name, t[2]);
}
}  // namespace

int main(int argc, char **argv) {
  if (argc > 1) threadLimit() = std::clamp(std::atoi(argv[1]), 1, 4);
  std::printf("threads: %d\n", std::min(threadLimit(), int(std::thread::hardware_concurrency())));
  Camera c;
  const Scene s = sceneRoom(1);
  const Pose pa = lookAt(vec3(0, -0.2, 0), vec3(0, 0.2, 4)), pb{pa.R, pa.t + vec3(-0.25, 0, 0)};
  Rendered ra, rb;
  bench("render 320x240, 9 rays per pixel", 1, [&](int) { ra = render(s, c, pa, 320, 240); });
  rb = render(s, c, pb, 320, 240);
  const Img a = toGray(ra.rgb), b = toGray(rb.rgb);
  const Img8 bytes = toByte(ra.rgb);
  std::vector<uint8_t> png;
  bench("PNG encode 320x240 RGB", 1, [&](int) { png = encodePng(bytes); });
  std::printf("  %zu bytes from %zu\n", png.size(), bytes.d.size());
  bench("PNG decode", 1, [&](int) { decodePng(png); });
  bench("Gaussian sigma 4, separable", 1, [&](int) { gaussian(a, 4); });
  bench("Gaussian sigma 4, recursive", 1, [&](int) { gaussianRecursive(a, 4); });
  std::vector<Keypoint> ka, kb;
  std::vector<Desc> da, db;
  bench("DoG detect and describe", 1, [&](int) { detectDog(a, DogParams{}, ka, da); });
  detectDog(b, DogParams{}, kb, db);
  std::printf("  %zu and %zu keypoints\n", ka.size(), kb.size());
  std::vector<Match> m;
  bench("KD forest matching, mutual", 1, [&](int) { m = matchDesc(da, db, 0.8, true, 1); });
  std::printf("  %zu matches\n", m.size());
  Pts2 x, y;
  for (auto &e : m) {
    x.push_back(normalise(c, vec2(ka[size_t(e.a)].x, ka[size_t(e.a)].y)));
    y.push_back(normalise(c, vec2(kb[size_t(e.b)].x, kb[size_t(e.b)].y)));
  }
  Rng g(3);
  std::vector<Pts2> p5, q5, p7, q7;
  for (int k = 0; k < 200; ++k) {
    Pts2 u, v;
    for (int i = 0; i < 7; ++i) {
      const Vec3 X = Vec3{{g.uniform(-2, 2), g.uniform(-2, 2), g.uniform(3, 8)}};
      u.push_back(dehom(X));
      v.push_back(dehom(expSO3(vec3(0.1, 0.1, 0)) * X + vec3(1, 0, 0)));
    }
    p7.push_back(u);
    q7.push_back(v);
    p5.emplace_back(u.begin(), u.begin() + 5);
    q5.emplace_back(v.begin(), v.begin() + 5);
  }
  bench("five-point solver", 200, [&](int i) { essential5(p5[size_t(i)], q5[size_t(i)]); });
  bench("seven-point solver", 200, [&](int i) { fundamental7(p7[size_t(i)], q7[size_t(i)]); });
  bench("P3P", 200, [&](int i) {
    const Vec3 r[3] = {hom(q5[size_t(i)][0]), hom(q5[size_t(i)][1]), hom(q5[size_t(i)][2])}, X[3] = {vec3(0, 0, 4), vec3(1, 0, 5), vec3(0, 1, 4.5)};
    p3p(r, X);
  });
  RansacOptions ro;
  ro.threshold = 1.5 / c.fx;
  bench("RANSAC essential on those matches", 1, [&](int) { ransacEssential(x, y, ro); });
  SgmOptions so;
  bench("SGM 320x240x64, 8 paths", 1, [&](int) { sgm(a, b, so); });
  const Img ah = halve(a), bh = halve(b);
  bench("TV-L1 flow 160x120", 1, [&](int) { tvl1Flow(ah, bh, FlowOptions{}); });
  std::vector<Vec2> pts;
  for (auto &k : harris(a, 1.5, 0.02, 4, 300)) pts.push_back(vec2(k.x, k.y));
  bench("Lucas-Kanade affine, 300 points", 1, [&](int) {
    LkOptions o;
    o.model = LkModel::affine;
    trackLk(a, b, pts, o);
  });
  bench("direct odometry 320x240", 1, [&](int) { directOdometry(a, ra.depth, b, c, Pose{}, VoOptions{}); });
  BaProblem ba;
  ba.cams.push_back(c);
  for (int i = 0; i < 20; ++i) {
    ba.poses.push_back(lookAt(vec3(0.3 * i - 3, 0, 0), vec3(0.3 * i - 3, 0, 5)));
    ba.camOf.push_back(0);
  }
  for (int k = 0; k < 2000; ++k) {
    const Vec3 X = Vec3{{g.uniform(-5, 5), g.uniform(-2, 2), g.uniform(4, 7)}};
    const int id = int(ba.points.size());
    ba.points.push_back(X);
    for (int i = 0; i < 20; ++i) {
      const Vec2 u = c.project(ba.poses[size_t(i)] * X);
      if (u[0] > 0 && u[1] > 0 && u[0] < 320 && u[1] < 240) ba.obs.push_back({i, id, u + Vec2{{g.normal(), g.normal()}} * 0.4});
    }
  }
  for (auto &X : ba.points) X += randomVec(g, 0.03);
  std::printf("  bundle: 20 views, %zu points, %zu observations\n", ba.points.size(), ba.obs.size());
  bench("bundle adjustment, 10 iterations", 1, [&](int) {
    BaProblem q = ba;
    BaOptions o;
    o.maxIterations = 10;
    o.relTol = 0;
    bundleAdjust(q, o);
  });
  Img8 marks(320, 240);
  for (int y0 = 0; y0 < 240; ++y0)
    for (int x0 = 0; x0 < 320; ++x0) marks.at(x0, y0) = y0 < 20 ? 1 : std::abs(x0 - 150) < 25 && std::abs(y0 - 160) < 20 ? 2 : 0;
  bench("graph-cut segmentation 320x240, 3 rounds", 1, [&](int) { segmentStrokes(ra.rgb, marks); });
  bench("SLIC 320x240, 200 regions", 1, [&](int) { slic(ra.rgb, 200, 12); });
  return 0;
}
