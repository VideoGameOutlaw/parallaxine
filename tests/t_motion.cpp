#include "features/features.hpp"
#include "motion/motion.hpp"
#include "render/render.hpp"
#include "test.hpp"
#include <algorithm>
#include <map>
#include <numeric>
using namespace plx;

namespace {
Camera cam320() {
  Camera c;
  c.fx = c.fy = 300;
  c.cx = 159.5;
  c.cy = 119.5;
  return c;
}
// Exact flow of a rigid scene from depth and relative pose, with a visibility mask.
Img truthFlow(const Camera &c, const Rendered &a, const Pose &pa, const Rendered &b, const Pose &pb, Img8 &mask) {
  Img f(a.depth.w, a.depth.h, 2);
  mask = Img8(f.w, f.h);
  const Pose rel = pb * pa.inverse();
  for (int y = 0; y < f.h; ++y)
    for (int x = 0; x < f.w; ++x) {
      const double z = double(a.depth.at(x, y));
      if (z <= 0) continue;
      const Vec3 q = rel * vec3((x - c.cx) / c.fx * z, (y - c.cy) / c.fy * z, z);
      const Vec2 u = c.project(q);
      f.at(x, y, 0) = float(u[0] - x);
      f.at(x, y, 1) = float(u[1] - y);
      const int X = int(std::lround(u[0])), Y = int(std::lround(u[1]));
      if (X < 2 || Y < 2 || X >= f.w - 2 || Y >= f.h - 2) continue;
      mask.at(x, y) = std::abs(double(b.depth.at(X, Y)) - q[2]) < 0.02 * q[2];
    }
  return f;
}
}  // namespace

TEST(lk_tracks_subpixel_motion) {
  const Camera c = cam320();
  const Scene s = sceneRoom(11);
  const Pose pa = lookAt(vec3(0, -0.2, 0), vec3(0, 0.2, 4)), pb{expSO3(vec3(0.012, -0.02, 0.03)) * pa.R, pa.t + vec3(0.06, -0.02, 0.05)};
  RenderOptions ro;
  ro.noise = 0.005;
  const Rendered ra = render(s, c, pa, 320, 240, ro);
  ro.seed = 2;
  const Rendered rb = render(s, c, pb, 320, 240, ro);
  Img8 mask;
  const Img f = truthFlow(c, ra, pa, rb, pb, mask);
  const Img a = toGray(ra.rgb), b = toGray(rb.rgb);
  std::vector<Vec2> pts;
  for (auto &k : harris(a, 1.5, 0.05, 5, 250)) pts.push_back(vec2(k.x, k.y));
  for (LkModel m : {LkModel::translation, LkModel::affine}) {
    LkOptions o;
    o.model = m;
    o.maxResidual = 0.05;
    std::vector<double> e;
    int lost = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
      if (pts[i][0] < 0) continue;
      const int x = int(std::lround(pts[i][0])), y = int(std::lround(pts[i][1]));
      if (!mask.at(x, y) || x < 12 || y < 12 || x > 307 || y > 227) pts[i] = vec2(-1, -1);
    }
    const auto t = trackLk(a, b, pts, o);
    for (size_t i = 0; i < pts.size(); ++i) {
      if (pts[i][0] < 0) continue;
      if (!t[i].ok) { ++lost; continue; }
      const double dx = double(bilinear(f, pts[i][0], pts[i][1], 0)), dy = double(bilinear(f, pts[i][0], pts[i][1], 1));
      e.push_back(std::hypot(t[i].x - pts[i][0] - dx, t[i].y - pts[i][1] - dy));
    }
    std::sort(e.begin(), e.end());
    NOTE("%s: %zu tracked, %d lost, median error %.3f px, 90th percentile %.3f px", m == LkModel::affine ? "affine" : "translation", e.size(), lost, e[e.size() / 2], e[e.size() * 9 / 10]);
    CHECK(e.size() > 100);
    CHECK_LT(e[e.size() / 2], 0.15);
  }
  // an affine warp of the image is recovered together with its matrix
  Mat3 A = Mat3::identity();
  A(0, 0) = 1.06; A(0, 1) = 0.08; A(1, 0) = -0.05; A(1, 1) = 0.97;
  A(0, 2) = 160 - A(0, 0) * 160 - A(0, 1) * 120 + 1.7;
  A(1, 2) = 120 - A(1, 0) * 160 - A(1, 1) * 120 - 0.9;
  const Img w = warpHomography(a, inverse(A), 320, 240);
  LkOptions o;
  o.model = LkModel::affine;
  int good = 0, n = 0;
  for (auto &t : trackLk(a, w, pts, o)) {
    if (!t.ok) continue;
    ++n;
    good += std::abs(t.A(0, 0) - 1.06) < 0.02 && std::abs(t.A(0, 1) - 0.08) < 0.02 && std::abs(t.A(1, 0) + 0.05) < 0.02 && std::abs(t.A(1, 1) - 0.97) < 0.02;
  }
  NOTE("affine matrix recovered within 0.02 for %d of %d tracks", good, n);
  CHECK(good > 0.8 * n);
  CHECK(n > 80);
}
TEST(tvl1_flow_error_table) {
  const Camera c = cam320();
  const Scene s = sceneRoom(12);
  RenderOptions ro;
  ro.noise = 0.005;
  const Pose pa = lookAt(vec3(0, -0.2, 0), vec3(0, 0.2, 4));
  const std::vector<std::pair<const char *, Pose>> motions{{"sideways", {pa.R, pa.t + vec3(0.12, 0, 0)}},
                                                          {"forward", {pa.R, pa.t + vec3(0, 0, -0.2)}},
                                                          {"rotation", {expSO3(vec3(0.01, 0.02, 0.04)) * pa.R, pa.t}}};
  Camera h = c;
  h.fx = h.fy = 150;
  h.cx = 79.5;
  h.cy = 59.5;
  const Rendered ra = render(s, h, pa, 160, 120, ro);
  for (auto &m : motions) {
    ro.seed = 2;
    const Rendered rb = render(s, h, m.second, 160, 120, ro);
    Img8 mask;
    const Img t = truthFlow(h, ra, pa, rb, m.second, mask);
    const Img f = tvl1Flow(toGray(ra.rgb), toGray(rb.rgb), FlowOptions{});
    double bad = 0;
    const double e = endpointError(f, t, mask, &bad), z = endpointError(Img(160, 120, 2), t, mask);
    NOTE("%-9s mean true motion %.2f px, endpoint error %.3f px, over one pixel %.1f%%", m.first, z, e, 100 * bad);
    CHECK_LT(e, 0.35);
    CHECK_LT(e * 4, z);
  }
}
TEST(direct_odometry_pose) {
  const Camera c = cam320();
  const Scene s = sceneRoom(13);
  Rng g(91);
  double wr = 0, wt = 0;
  RenderOptions ro;
  ro.noise = 0.01;
  ro.samples = 2;
  for (int it = 0; it < 5; ++it) {
    const Pose pa = lookAt(vec3(0.1 * it, -0.2, 0), vec3(0, 0.2, 4)), d{expSO3(randomVec(g, 0.012)), randomVec(g, 0.03)};
    ro.seed = 10 + uint64_t(it);
    const Rendered ra = render(s, c, pa, 320, 240, ro);
    ro.seed = 50 + uint64_t(it);
    const Rendered rb = render(s, c, d * pa, 320, 240, ro);
    const Pose e = directOdometry(toGray(ra.rgb), ra.depth, toGray(rb.rgb), c, Pose{}, VoOptions{});
    wr = std::max(wr, rotationAngle(e.R, d.R));
    wt = std::max(wt, (e.t - d.t).norm());
  }
  NOTE("largest rotation error %.5f rad, translation error %.5f (motion about 0.02 rad, 0.05)", wr, wt);
  CHECK_LT(wr, 0.002);
  CHECK_LT(wt, 0.006);
}
TEST(background_subtraction_on_a_flickering_scene) {
  Rng g(92);
  const int w = 80, h = 60;
  BackgroundModel m(w, h);
  double tp = 0, fp = 0, fn = 0;
  for (int f = 0; f < 120; ++f) {
    Img im(w, h);
    const int bx = f < 70 ? -100 : (f - 70) * 2;
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        double v = 0.4 + 0.2 * std::sin(x * 0.3) + 0.01 * g.normal();
        if (y < 12 && (f / 3) % 2) v += 0.25;  // a bimodal background band
        if (x >= bx && x < bx + 14 && y >= 25 && y < 45) v = 0.9 + 0.01 * g.normal();
        im.at(x, y) = float(v);
      }
    const Img8 fgm = m.update(im);
    if (f < 72) continue;
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const bool t = x >= bx && x < bx + 14 && y >= 25 && y < 45, d = fgm.at(x, y) != 0;
        tp += t && d;
        fp += !t && d;
        fn += t && !d;
      }
  }
  NOTE("precision %.3f recall %.3f", tp / (tp + fp), tp / (tp + fn));
  CHECK(tp / (tp + fn) > 0.93);
  CHECK(tp / (tp + fp) > 0.75);
}
TEST(hungarian_matches_permutations) {
  Rng g(93);
  for (int it = 0; it < 1500; ++it) {
    const int n = 1 + g.below(6), m = 1 + g.below(6);
    MatX c(n, m);
    for (double &v : c.a) v = it % 3 == 0 ? g.below(4) : g.uniform(-5, 10);
    if (it % 2)
      for (double &v : c.a)
        if (g.uniform() < 0.25) v = 1e18;
    // brute force over all injective maps, most assignments first, then least cost
    int bestCount = -1;
    double best = 0;
    std::vector<int> col(size_t(m + n));
    std::iota(col.begin(), col.end(), 0);
    std::vector<int> pick(size_t(n), -1);
    std::function<void(int, unsigned, int, double)> rec = [&](int i, unsigned used, int count, double cost) {
      if (i == n) {
        if (count > bestCount || (count == bestCount && cost < best)) {
          bestCount = count;
          best = cost;
        }
        return;
      }
      rec(i + 1, used, count, cost);
      for (int j = 0; j < m; ++j)
        if (!(used >> j & 1) && c(i, j) < 1e17) rec(i + 1, used | 1u << j, count + 1, cost + c(i, j));
    };
    rec(0, 0, 0, 0);
    const auto a = hungarian(c);
    int count = 0;
    double cost = 0;
    unsigned used = 0;
    for (int i = 0; i < n; ++i)
      if (a[size_t(i)] >= 0) {
        CHECK(!(used >> a[size_t(i)] & 1));
        used |= 1u << a[size_t(i)];
        CHECK(c(i, a[size_t(i)]) < 1e17);
        ++count;
        cost += c(i, a[size_t(i)]);
      }
    CHECK(count == bestCount);
    CHECK_NEAR(cost, best, 1e-9);
  }
}
TEST(kalman_is_consistent) {
  // normalised estimation error squared must average the state dimension
  Rng g(94);
  double nees = 0;
  int n = 0;
  for (int run = 0; run < 200; ++run) {
    Kalman k;
    double x[4] = {0, 0, g.normal() * 3, g.normal() * 3};
    k.init(Vec2{{x[0] + g.normal(), x[1] + g.normal()}}, 1, 9);
    for (int t = 0; t < 40; ++t) {
      const double q = 0.3;
      for (int a = 0; a < 2; ++a) {
        // exact discrete white-acceleration noise with covariance q [[1/3,1/2],[1/2,1]]
        const double u = g.normal(), v = g.normal(), l11 = std::sqrt(q / 3), l21 = q / 2 / l11, l22 = std::sqrt(q - l21 * l21);
        x[a] += x[a + 2] + l11 * u;
        x[a + 2] += l21 * u + l22 * v;
      }
      k.predict(q);
      k.update(Vec2{{x[0] + 0.8 * g.normal(), x[1] + 0.8 * g.normal()}}, 0.64);
      MatX P(4, 4);
      VecX e(4), s;
      for (int i = 0; i < 16; ++i) P.a[size_t(i)] = k.P[i];
      for (int i = 0; i < 4; ++i) e[size_t(i)] = k.x[i] - x[i];
      CHECK(solveCholesky(P, e, s));
      for (int i = 0; i < 4; ++i) nees += e[size_t(i)] * s[size_t(i)];
      ++n;
    }
  }
  NOTE("mean normalised error squared %.3f for a 4-dimensional state", nees / n);
  CHECK_NEAR(nees / n, 4, 0.25);
}
TEST(tracker_keeps_identities_through_crossings) {
  Rng g(95);
  Tracker t;
  const int objects = 6, frames = 100;
  std::map<int, std::map<int, int>> votes;  // object -> track id -> count
  for (int f = 0; f < frames; ++f) {
    std::vector<Vec2> det, truth;
    for (int o = 0; o < objects; ++o) {
      const Vec2 p = vec2(20 + (o % 2 ? 260 - 2.6 * f : 2.6 * f), 30 + 32 * o + (o % 2 ? -0.32 : 0.32) * f);
      truth.push_back(p);
      if (g.uniform() < 0.9) det.push_back(p + Vec2{{g.normal(), g.normal()}});  // 10% missed
    }
    if (g.uniform() < 0.3) det.push_back(Vec2{{g.uniform(0, 300), g.uniform(0, 240)}});  // clutter
    t.step(det);
    for (auto &k : t.tracks) {
      if (k.hits < t.confirm) continue;
      for (int o = 0; o < objects; ++o)
        if (std::hypot(k.kf.x[0] - truth[size_t(o)][0], k.kf.x[1] - truth[size_t(o)][1]) < 4) ++votes[o][k.id];
    }
  }
  int kept = 0;
  for (auto &[o, v] : votes) {
    int best = 0;
    for (auto &q : v) best = std::max(best, q.second);
    kept += best > 0.85 * frames;
  }
  NOTE("%d of %d objects followed by one identity for over 85%% of the sequence", kept, objects);
  CHECK(kept == objects);
}
