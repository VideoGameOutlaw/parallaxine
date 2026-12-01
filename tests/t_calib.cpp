#include "calib/calib.hpp"
#include "render/render.hpp"
#include "test.hpp"
#include <algorithm>
#include <bit>
using namespace plx;

namespace {
Camera makeCam(Lens l) {
  Camera c;
  c.lens = l;
  c.fx = 420;
  c.fy = 424;
  c.cx = 318;
  c.cy = 242;
  if (l == Lens::radtan) c.k = {-0.22, 0.08, 0.0012, -0.0009, -0.01};
  if (l == Lens::fisheye) {
    c.fx = c.fy = 260;
    c.k = {-0.02, 0.006, -0.002, 0.0003, 0};
  }
  return c;
}
Pts3 boardPoints(int cols, int rows, double cell) {
  Pts3 X;
  for (int j = 0; j < rows; ++j)
    for (int i = 0; i < cols; ++i) X.push_back(vec3((i + 1) * cell, (j + 1) * cell, 0));
  return X;
}
Pose boardPose(Rng &g, const Vec3 &mid, double dist, double tilt, double spread) {
  Pose p;
  p.R = expSO3(Vec3{{g.uniform(-tilt, tilt), g.uniform(-tilt, tilt), g.uniform(-0.6, 0.6)}});
  p.t = Vec3{{g.uniform(-spread, spread), g.uniform(-spread, spread), dist * g.uniform(0.8, 1.3)}} - p.R * mid;
  return p;
}
}  // namespace

TEST(camera_jacobians_match_dual_numbers) {
  Rng g(31);
  double worst = 0, inv = 0;
  for (int it = 0; it < 3000; ++it) {
    const Camera c = makeCam(Lens(it % 3));
    const Vec3 x = it % 50 == 2 ? vec3(1e-12, 0, 2) : Vec3{{g.uniform(-1, 1), g.uniform(-1, 1), g.uniform(1, 4)}};
    Mat<2, 3> jx;
    Mat<2, 9> jp;
    const Vec2 u = c.projectJ(x, jx, jp);
    using D = Dual<12>;
    D p[9];
    const auto pr = c.params();
    for (int i = 0; i < 9; ++i) p[i] = D::var(pr[i], 3 + i);
    V3<D> X;
    for (int i = 0; i < 3; ++i) X[i] = D::var(x[i], i);
    const auto r = Camera::projectT<D>(c.lens, p, X);
    for (int e = 0; e < 2; ++e) {
      CHECK_NEAR(r[e].v, u[e], 1e-9);
      for (int k = 0; k < 3; ++k) worst = std::max(worst, std::abs(r[e].d[k] - jx(e, k)) / 400);
      for (int k = 0; k < 9; ++k) {
        if (x[0] == 1e-12 && k >= 4) continue;  // limit on the optical axis, where both are zero to rounding
        worst = std::max(worst, std::abs(r[e].d[3 + k] - jp(e, k)) / 400);
      }
    }
    Vec3 d;
    CHECK(c.ray(u, d));
    inv = std::max(inv, (c.project(d) - u).norm());
  }
  NOTE("largest relative Jacobian difference %.1e, largest project(ray) error %.1e px", worst, inv);
  CHECK_LT(worst, 1e-11);
  CHECK_LT(inv, 1e-9);
}

TEST(calibration_error_follows_its_covariance) {
  for (Lens l : {Lens::pinhole, Lens::radtan, Lens::fisheye}) {
    Rng g(32 + uint64_t(l));
    const Camera truth = makeCam(l);
    const double cell = 0.06, sig = 0.2;
    const Pts3 X = boardPoints(8, 5, cell);
    const Vec3 mid = vec3(4.5 * cell, 3 * cell, 0);
    const int trials = 60, m = truth.paramCount();
    double chi = 0, sg = 0, worstZ = 0;
    int ok = 0;
    for (int t = 0; t < trials; ++t) {
      std::vector<CalibView> views;
      while (views.size() < 10) {
        const Pose p = boardPose(g, mid, l == Lens::fisheye ? 0.35 : 0.6, 0.7, l == Lens::fisheye ? 0.15 : 0.08);
        CalibView v;
        v.X = X;
        for (auto &q : X) {
          const Vec3 c = p * q;
          v.x.push_back(truth.project(c));
          if (c[2] < 0.08) v.x.back()[0] = -1;
        }
        if (std::any_of(v.x.begin(), v.x.end(), [](const Vec2 &u) { return u[0] < 0 || u[1] < 0 || u[0] > 639 || u[1] > 479; })) continue;
        for (auto &u : v.x) u += Vec2{{g.normal(), g.normal()}} * sig;
        views.push_back(v);
      }
      const auto c = calibrate(views, l, 640, 480);
      CHECK(c.ok);
      if (!c.ok) continue;
      ++ok;
      VecX e(size_t(m), 0.0), s;
      const auto a = c.cam.params(), b = truth.params();
      for (int i = 0; i < m; ++i) {
        e[i] = a[i] - b[i];
        worstZ = std::max(worstZ, std::abs(e[i]) / std::sqrt(c.covariance(i, i)));
      }
      CHECK(solveCholesky(c.covariance, e, s));
      for (int i = 0; i < m; ++i) chi += e[i] * s[i];
      sg += c.sigma;
    }
    const double mean = chi / ok, sd = std::sqrt(2.0 * m / ok);
    NOTE("lens %d: mean chi-square %.2f for %d parameters (one sigma %.2f), noise estimate %.4f (true %.2f), largest |z| %.1f", int(l), mean, m, sd, sg / ok, sig, worstZ);
    CHECK_LT(std::abs(mean - m), 4 * sd);
    CHECK_NEAR(sg / ok, sig, 0.005);
  }
}

TEST(calibration_refuses_degenerate_views) {
  // Fronto-parallel boards at varying distances do not determine the focal length.
  const Camera truth = makeCam(Lens::pinhole);
  const Pts3 X = boardPoints(8, 5, 0.06);
  std::vector<CalibView> views;
  for (int i = 0; i < 4; ++i) {
    CalibView v;
    v.X = X;
    for (auto &q : X) v.x.push_back(truth.project(q + vec3(-0.27 + 0.01 * i, -0.18, 0.6 + 0.1 * i)));
    views.push_back(v);
  }
  const auto c = calibrate(views, Lens::pinhole, 640, 480);
  const double rel = c.ok ? std::sqrt(c.covariance(0, 0)) / (c.sigma + 1e-300) : 1e9;
  NOTE("parallel boards: %s, focal uncertainty %.1e px per pixel of noise", c.ok ? "solved" : "refused", rel);
  CHECK(!c.ok || rel > 1e3);
}

TEST(checkerboard_rendered_detection_and_calibration) {
  const int cols = 8, rows = 5, px = 24, margin = 24;
  const Img board = drawCheckerboard(cols, rows, px, margin);
  const double width = 0.6, cell = width * px / board.w, off = width * margin / board.w;
  Pts3 X;
  for (int j = 0; j < rows; ++j)
    for (int i = 0; i < cols; ++i) X.push_back(vec3(off + (i + 1) * cell, off + (j + 1) * cell, 0));
  const Vec3 mid = vec3(width / 2, width * board.h / board.w / 2, 0);
  const Scene sc = sceneTarget(board, width);
  for (Lens l : {Lens::radtan, Lens::fisheye}) {
    Rng g(40 + uint64_t(l));
    const Camera truth = makeCam(l);
    std::vector<CalibView> views;
    double se = 0;
    int n = 0, shown = 0, wrong = 0;
    while (shown < 12) {
      const Pose p = boardPose(g, mid, l == Lens::fisheye ? 0.5 : 0.75, 0.55, 0.08);
      bool vis = true;
      for (auto &q : X) {
        const Vec2 u = truth.project(p * q);
        vis = vis && u[0] > 12 && u[1] > 12 && u[0] < 627 && u[1] < 467;
      }
      if (!vis) continue;
      ++shown;
      RenderOptions ro;
      ro.noise = 0.01;
      ro.seed = uint64_t(shown);
      const Img im = toGray(render(sc, truth, p, 640, 480, ro).rgb);
      CalibView v{X, findCheckerboard(im, cols, rows)};
      if (v.x.empty()) continue;
      double worst = 0;
      for (size_t i = 0; i < X.size(); ++i) {
        const Vec2 d = v.x[i] - truth.project(p * X[i]);
        se += d.dot(d);
        worst = std::max(worst, d.norm());
        ++n;
      }
      wrong += worst > 2;
      views.push_back(v);
    }
    const auto c = calibrate(views, l, 640, 480);
    const double rms = std::sqrt(se / std::max(1, n));
    NOTE("lens %d: %zu of %d boards found, corner rms %.3f px, fx %.2f (true %.2f), cx %.2f (true %.2f), residual rms %.3f", int(l), views.size(), shown, rms,
         c.cam.fx, truth.fx, c.cam.cx, truth.cx, c.rms);
    CHECK(views.size() >= 11);
    CHECK(wrong == 0);
    CHECK_LT(rms, 0.12);
    CHECK(c.ok);
    CHECK_LT(std::abs(c.cam.fx / truth.fx - 1), 0.01);
  }
}

TEST(marker_dictionary_and_error_correction) {
  const auto &codes = markerCodes();
  CHECK(int(codes.size()) == kMarkerCount);
  int dmin = 99;
  for (size_t i = 0; i < codes.size(); ++i) {
    uint64_t r = codes[i];
    for (int k = 0; k < 4; ++k) {
      for (size_t j = 0; j < codes.size(); ++j)
        if (i != j || k) dmin = std::min(dmin, std::popcount(r ^ codes[j]));
      r = rotateCode(r);
    }
    CHECK(r == codes[i]);
  }
  CHECK(dmin >= kMarkerDistance);
  Rng g(33);
  int bad = 0, falsePos = 0;
  const int N = 20000;
  for (int it = 0; it < N; ++it) {
    const int id = g.below(kMarkerCount), rot = g.below(4), e = g.below(6);
    uint64_t c = codes[id];
    for (int k = 0; k < rot; ++k) c = rotateCode(c);
    uint64_t flips = 0;
    while (std::popcount(flips) < e) flips |= 1ull << g.below(36);
    const MarkerId m = decodeMarker(c ^ flips);
    bad += m.id != id || m.errors != e || (m.rotation + rot) % 4 != 0;
    falsePos += decodeMarker(g.next() >> 28, 4).id >= 0;
  }
  NOTE("minimum distance %d; %d of %d corrupted codes misread; random words accepted at four errors: %.3f%%", dmin, bad, N, 100.0 * falsePos / N);
  CHECK(bad == 0);
}

TEST(marker_detection_on_rendered_views) {
  Rng g(34);
  const Camera cam = makeCam(Lens::radtan);
  int shown = 0, found = 0, wrong = 0;
  double se = 0;
  for (int it = 0; it < 40; ++it) {
    const int id = g.below(kMarkerCount);
    const Img pic = drawMarker(id, 16, 2);
    const double W = 0.3;
    const Scene sc = sceneTarget(pic, W);
    Pose p;
    p.R = expSO3(Vec3{{g.uniform(-0.8, 0.8), g.uniform(-0.8, 0.8), g.uniform(-3.1, 3.1)}});
    p.t = Vec3{{g.uniform(-0.2, 0.2), g.uniform(-0.12, 0.12), g.uniform(0.6, 1.4)}} - p.R * vec3(W / 2, W / 2, 0);
    RenderOptions ro;
    ro.noise = 0.02;
    ro.seed = uint64_t(it) + 1;
    const Img im = toGray(render(sc, cam, p, 640, 480, ro).rgb);
    ++shown;
    const double a = W * 2 / 12, b = W * 10 / 12;
    const Vec3 c[4] = {vec3(a, a, 0), vec3(b, a, 0), vec3(b, b, 0), vec3(a, b, 0)};
    bool hit = false;
    for (const MarkerHit &h : findMarkers(im)) {
      if (h.code.id != id) {
        ++wrong;
        continue;
      }
      double e = 0;
      for (int k = 0; k < 4; ++k) e += std::pow((h.corner[k] - cam.project(p * c[k])).norm(), 2) / 4;
      if (e > 9) {
        ++wrong;
        continue;
      }
      hit = true;
      se += e;
    }
    found += hit;
  }
  // false alarms on texture
  int alarms = 0;
  for (int s = 0; s < 4; ++s) alarms += int(findMarkers(toGray(render(sceneRoom(uint64_t(s) + 50), cam, lookAt(vec3(0.3 * s - 0.5, 0, -0.5), vec3(0, 0.3, 4)), 640, 480).rgb)).size());
  NOTE("%d of %d found, %d wrong, corner rms %.3f px, %d false alarms on four textured scenes", found, shown, wrong, std::sqrt(se / std::max(1, found)), alarms);
  CHECK(found >= 38);
  CHECK(wrong == 0);
  CHECK(alarms == 0);
  CHECK_LT(std::sqrt(se / std::max(1, found)), 0.35);
}

TEST(hand_eye_recovers_transform) {
  Rng g(35);
  for (int it = 0; it < 500; ++it) {
    const Pose X{randomRotation(g), randomVec(g)};
    std::vector<Pose> A, B;
    for (int k = 0; k < 4; ++k) {
      const Pose b{expSO3(randomVec(g, 0.6)), randomVec(g)};
      B.push_back(b);
      A.push_back(X * b * X.inverse());
    }
    const auto r = handEye(A, B);
    CHECK(r.has_value());
    if (r) CHECK_LT(rotationAngle(r->R, X.R) + (r->t - X.t).norm(), 1e-6);
    std::vector<Pose> A1{A[0], A[0]}, B1{B[0], B[0]};
    CHECK(!handEye(A1, B1));
  }
}
