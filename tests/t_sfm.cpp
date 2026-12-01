#include "render/render.hpp"
#include "sfm/sfm.hpp"
#include "test.hpp"
#include <algorithm>
using namespace plx;

namespace {
BaProblem makeBa(Rng &g, int nv, int np, double noise, bool chainVisibility = false, Lens lens = Lens::pinhole) {
  BaProblem p;
  Camera c;
  c.lens = lens;
  if (lens != Lens::pinhole) c.k = {-0.1, 0.03, 0.001, -0.001, 0};
  if (lens == Lens::fisheye) c.k = {-0.02, 0.005, 0.001, 0, 0};
  p.cams.push_back(c);
  for (int i = 0; i < nv; ++i) {
    const double a = chainVisibility ? 0.0 : 0.25 * (i - nv / 2.0);
    const Vec3 eye = chainVisibility ? vec3(0.9 * i, 0.1 * std::sin(i), 0) : vec3(5 * std::sin(a), 0.4 * g.normal(), 5 - 5 * std::cos(a));
    p.poses.push_back(lookAt(eye, chainVisibility ? eye + vec3(0, 0, 5) : vec3(0, 0, 5)));
    p.camOf.push_back(0);
  }
  for (int k = 0; k < np; ++k) {
    const Vec3 X = chainVisibility ? Vec3{{g.uniform(-2, 0.9 * nv + 2), g.uniform(-1.5, 1.5), g.uniform(4, 6)}} : vec3(0, 0, 5) + randomVec(g, 0.9);
    std::vector<BaObs> o;
    for (int i = 0; i < nv; ++i) {
      const Vec3 q = p.poses[i] * X;
      const Vec2 u = c.project(q);
      if (q[2] < 0.5 || u[0] < 0 || u[1] < 0 || u[0] > 320 || u[1] > 240) continue;
      o.push_back({i, int(p.points.size()), u + Vec2{{g.normal(), g.normal()}} * noise});
    }
    if (o.size() < 2) continue;
    p.points.push_back(X);
    p.obs.insert(p.obs.end(), o.begin(), o.end());
  }
  return p;
}
void shake(Rng &g, BaProblem &p, double r, double t, double x) {
  for (size_t i = 1; i < p.poses.size(); ++i) p.poses[i] = {expSO3(randomVec(g, r)) * p.poses[i].R, p.poses[i].t + randomVec(g, t)};
  for (auto &X : p.points) X += randomVec(g, x);
}
// Rotation and centre errors after the best similarity between camera centres.
void poseErrors(const std::vector<Pose> &est, const std::vector<Pose> &gt, double &rot, double &pos) {
  Pts3 a, b;
  for (size_t i = 0; i < est.size(); ++i) {
    a.push_back(est[i].centre());
    b.push_back(gt[i].centre());
  }
  const auto s = alignPoints(a, b, true);
  rot = pos = 0;
  if (!s) { rot = pos = 1e9; return; }
  for (size_t i = 0; i < est.size(); ++i) {
    rot = std::max(rot, rotationAngle(est[i].R * s->R.t(), gt[i].R));
    pos = std::max(pos, (*s * a[i] - b[i]).norm());
  }
}
}  // namespace

TEST(ba_jacobian_matches_dual_numbers) {
  Rng g(41);
  double worst = 0;
  for (int it = 0; it < 2000; ++it) {
    Camera c;
    c.lens = Lens(it % 3);
    if (c.lens != Lens::pinhole) c.k = {-0.1, 0.02, 0.001, 0.002, 0.003};
    const Pose p{randomRotation(g), Vec3{{g.normal(), g.normal(), 5}}};
    const Vec3 X = p.R.t() * (Vec3{{g.normal(), g.normal(), g.uniform(0, 1.5)}});
    using D = Dual<18>;
    V3<D> w, t, x;
    for (int k = 0; k < 3; ++k) {
      w[k] = D::var(0, k);
      t[k] = D::var(p.t[k], 3 + k);
      x[k] = D::var(X[k], 6 + k);
    }
    const auto E = expSO3T(w);
    Mat<3, 3, D> R;
    for (int i = 0; i < 9; ++i) R[i] = D(p.R[i]);
    const V3<D> q = E * (R * x) + t;
    D pr[9];
    const auto params = c.params();
    for (int k = 0; k < 9; ++k) pr[k] = D::var(params[k], 9 + k);
    const auto u = Camera::projectT<D>(c.lens, pr, q);
    Mat<2, 6> jc;
    Mat<2, 3> jx;
    Mat<2, 9> ji;
    reprojection(c, p, X, vec2(0, 0), &jc, &jx, &ji);
    for (int e = 0; e < 2; ++e) {
      double s = 1;
      for (int k = 0; k < 18; ++k) s = std::max(s, std::abs(u[e].d[k]));
      for (int k = 0; k < 6; ++k) worst = std::max(worst, std::abs(u[e].d[k] - jc(e, k)) / s);
      for (int k = 0; k < 3; ++k) worst = std::max(worst, std::abs(u[e].d[6 + k] - jx(e, k)) / s);
      for (int k = 0; k < 9; ++k) worst = std::max(worst, std::abs(u[e].d[9 + k] - ji(e, k)) / s);
    }
  }
  NOTE("largest relative difference %.1e", worst);
  CHECK_LT(worst, 1e-11);
}

TEST(ba_recovers_exact_scene) {
  for (Gauge gg : {Gauge::fixed, Gauge::free})
    for (Lens l : {Lens::pinhole, Lens::radtan, Lens::fisheye}) {
      Rng g(42);
      const BaProblem truth = makeBa(g, 7, 120, 0, false, l);
      BaProblem p = truth;
      shake(g, p, 0.02, 0.05, 0.08);
      BaOptions o;
      o.gauge = gg;
      const auto r = bundleAdjust(p, o);
      double rot, pos;
      poseErrors(p.poses, truth.poses, rot, pos);
      CHECK_LT(r.finalCost, 1e-12);
      CHECK_LT(rot, 1e-8);
      CHECK_LT(pos, 1e-7);
    }
}

TEST(ba_schur_step_equals_dense_normal_equations) {
  // One undamped step from the Schur complement must match a dense least-squares solve by QR.
  Rng g(43);
  BaProblem p = makeBa(g, 4, 25, 0.5);
  shake(g, p, 0.005, 0.01, 0.02);
  BaOptions o;
  o.maxIterations = 1;
  BaProblem q = p;
  // dense: unknowns are poses 1..3 (6 each) minus the held baseline component, then points
  const int np = int(p.points.size()), n = 18 + 3 * np;
  const Vec3 base = p.poses[1] * p.poses[0].centre();
  int held = 0;
  for (int k = 1; k < 3; ++k)
    if (std::abs(base[k]) > std::abs(base[held])) held = k;
  MatX J(2 * int(p.obs.size()) + n, n);
  VecX r(size_t(J.r), 0.0);
  VecX diag(size_t(n), 0.0);
  for (size_t i = 0; i < p.obs.size(); ++i) {
    Mat<2, 6> jc;
    Mat<2, 3> jx;
    const auto &ob = p.obs[i];
    const Vec2 e = reprojection(p.cams[0], p.poses[ob.view], p.points[ob.point], ob.px, &jc, &jx, nullptr);
    for (int a = 0; a < 2; ++a) {
      r[2 * i + a] = -e[a];
      for (int k = 0; k < 6 && ob.view; ++k)
        if (!(ob.view == 1 && k == 3 + held)) J(int(2 * i) + a, 6 * (ob.view - 1) + k) = jc(a, k);
      for (int k = 0; k < 3; ++k) J(int(2 * i) + a, 18 + 3 * ob.point + k) = jx(a, k);
    }
  }
  for (int j = 0; j < n; ++j) {
    double s = 0;
    for (int i = 0; i < 2 * int(p.obs.size()); ++i) s += J(i, j) * J(i, j);
    J(2 * int(p.obs.size()) + j, j) = s > 0 ? std::sqrt(1e-4 * s) : 1;  // the same Marquardt damping as the first try
  }
  const VecX d = lstsq(J, r);
  bundleAdjust(q, o);
  double worst = 0;
  for (int v = 1; v < 4; ++v) {
    const Vec3 w = logSO3(q.poses[v].R * p.poses[v].R.t()), t = q.poses[v].t - p.poses[v].t;
    for (int k = 0; k < 3; ++k) {
      worst = std::max(worst, std::abs(w[k] - d[6 * (v - 1) + k]));
      worst = std::max(worst, std::abs(t[k] - d[6 * (v - 1) + 3 + k]));
    }
  }
  for (int i = 0; i < np; ++i)
    for (int k = 0; k < 3; ++k) worst = std::max(worst, std::abs(q.points[i][k] - p.points[i][k] - d[18 + 3 * i + k]));
  NOTE("largest difference between the Schur step and dense QR %.1e", worst);
  CHECK_LT(worst, 1e-8);
}

TEST(ba_cost_is_gauge_invariant) {
  Rng g(44);
  double worst = 0, between = 0;
  for (int it = 0; it < 10; ++it) {
    BaProblem p = makeBa(g, 6, 80, 0.6);
    shake(g, p, 0.01, 0.03, 0.05);
    BaProblem q = p, f = p;
    const Similarity s{std::exp(g.normal()), randomRotation(g), randomVec(g, 3)};
    for (auto &X : q.points) X = s * X;
    for (auto &P : q.poses) {  // x = R X + t with X = (Y - t_s)/s rotated back, scaled by s
      const Mat3 R = P.R * s.R.t();
      P = {R, P.t * s.s - R * s.t};
    }
    BaOptions o;
    o.gauge = Gauge::free;
    const double a0 = baCost(p, o), b0 = baCost(q, o);
    CHECK_LT(std::abs(a0 - b0), 1e-6 * a0);
    const double a = bundleAdjust(p, o).finalCost, b = bundleAdjust(q, o).finalCost;
    o.gauge = Gauge::fixed;
    const double c = bundleAdjust(f, o).finalCost;
    worst = std::max(worst, std::abs(a - b) / a);
    between = std::max(between, std::abs(a - c) / a);
  }
  NOTE("relative cost difference after a random similarity %.1e, between free and fixed gauge %.1e", worst, between);
  CHECK_LT(worst, 1e-7);
  CHECK_LT(between, 1e-7);
}

TEST(ba_covariance_predicts_pose_error) {
  Rng g(45);
  const BaProblem truth = makeBa(g, 4, 60, 0);
  BaOptions o;
  const double sig = 0.4;
  const MatX C = poseCovariance(truth, o);
  double chi = 0;
  const int trials = 150;
  int dof = 0;
  for (int t = 0; t < trials; ++t) {
    BaProblem p = truth;
    for (auto &ob : p.obs) ob.px += Vec2{{g.normal(), g.normal()}} * sig;
    bundleAdjust(p, o);
    std::vector<int> id;
    VecX e;
    for (int v = 1; v < 4; ++v) {
      const Vec3 w = logSO3(p.poses[v].R * truth.poses[v].R.t()), d = p.poses[v].t - truth.poses[v].t;
      for (int k = 0; k < 6; ++k) {
        const int i = 6 * (v - 1) + k;
        if (C(i, i) <= 0) continue;
        id.push_back(i);
        e.push_back(k < 3 ? w[k] : d[k - 3]);
      }
    }
    dof = int(id.size());
    MatX S(dof, dof);
    for (int i = 0; i < dof; ++i)
      for (int j = 0; j < dof; ++j) S(i, j) = C(id[i], id[j]) * sig * sig;
    VecX x;
    CHECK(solveCholesky(S, e, x));
    for (int i = 0; i < dof; ++i) chi += e[i] * x[i] / trials;
  }
  NOTE("mean chi-square %.2f for %d degrees of freedom (one sigma %.2f)", chi, dof, std::sqrt(2.0 * dof / trials));
  CHECK_LT(std::abs(chi - dof), 4 * std::sqrt(2.0 * dof / trials));
  CHECK(dof == 17);
}

TEST(ba_covariance_of_invariants_is_gauge_free) {
  // The relative rotation of views 1 and 2 does not depend on the gauge, so both gauges must give it one covariance.
  Rng g(51);
  const BaProblem p = makeBa(g, 4, 60, 0);
  BaOptions fixed, free;
  free.gauge = Gauge::free;
  const MatX A = poseCovariance(p, fixed), B = poseCovariance(p, free);
  const Mat3 rel = p.poses[2].R * p.poses[1].R.t();
  auto cov = [&](const MatX &C, int v1, int v2) {  // w = w2 - rel w1
    Mat3 out;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        double s = C(v2 + i, v2 + j);
        for (int k = 0; k < 3; ++k) {
          s -= rel(i, k) * C(v1 + k, v2 + j) + C(v2 + i, v1 + k) * rel(j, k);
          for (int l = 0; l < 3; ++l) s += rel(i, k) * C(v1 + k, v1 + l) * rel(j, l);
        }
        out(i, j) = s;
      }
    return out;
  };
  const Mat3 a = cov(A, 0, 6), b = cov(B, 6, 12);
  NOTE("relative difference %.1e", (a - b).norm() / a.norm());
  CHECK_LT((a - b).norm(), 1e-6 * a.norm());
}

TEST(ba_envelope_and_robust_losses) {
  Rng g(46);
  BaProblem p = makeBa(g, 30, 400, 0.3, true);
  shake(g, p, 0.003, 0.01, 0.03);
  BaOptions o;
  const auto r = bundleAdjust(p, o);
  NOTE("30 views in a row: reduced system stores %d of %d entries (%.0f%%)", r.envelope, r.dense, 100.0 * r.envelope / r.dense);
  CHECK(r.envelope < r.dense / 2);
  // outliers: the robust losses must beat least squares by a wide margin
  const BaProblem truth = makeBa(g, 6, 100, 0);
  double err[4];
  int k = 0;
  for (Loss l : {Loss::none, Loss::huber, Loss::cauchy, Loss::tukey}) {
    Rng h(47);
    BaProblem q = truth;
    for (auto &ob : q.obs) ob.px += vec2(h.normal(), h.normal()) * 0.3;
    for (size_t i = 0; i < q.obs.size(); i += 12) q.obs[i].px += vec2(h.uniform(-60, 60), h.uniform(-60, 60));
    shake(h, q, 0.003, 0.01, 0.01);
    BaOptions bo;
    bo.loss = Loss::huber;
    bo.lossScale = 1;
    if (l == Loss::tukey) bundleAdjust(q, bo);  // redescending losses need a good start
    bo.loss = l;
    bo.lossScale = l == Loss::tukey ? 4 : 1;
    bundleAdjust(q, bo);
    double rot, pos;
    poseErrors(q.poses, truth.poses, rot, pos);
    err[k++] = pos;
  }
  NOTE("largest centre error with 8%% wrong observations: squared %.4f, Huber %.4f, Cauchy %.4f, Tukey %.4f", err[0], err[1], err[2], err[3]);
  CHECK_LT(err[2] * 5, err[0]);
  CHECK_LT(err[3] * 5, err[0]);
  for (Loss l : {Loss::huber, Loss::cauchy, Loss::tukey})  // weights are the derivative of rho
    for (double s : {0.1, 0.9, 1.5, 4.0, 30.0}) {
      const double h = 1e-5;
      CHECK_NEAR((lossRho(l, 1.3, s + h) - lossRho(l, 1.3, s - h)) / (2 * h), lossWeight(l, 1.3, s), 1e-4);
    }
}

TEST(ba_refines_intrinsics) {
  Rng g(48);
  BaProblem p = makeBa(g, 10, 200, 0.05, false, Lens::radtan);
  const Camera truth = p.cams[0];
  p.cams[0].fx *= 1.03;
  p.cams[0].fy *= 0.98;
  p.cams[0].cx += 3;
  p.cams[0].k[0] = 0;
  shake(g, p, 0.003, 0.01, 0.02);
  BaOptions o;
  o.intrinsicsMask = 0x1FF;
  bundleAdjust(p, o);
  NOTE("focal %.2f (true %.2f), cx %.2f (%.2f), k1 %.4f (%.4f)", p.cams[0].fx, truth.fx, p.cams[0].cx, truth.cx, p.cams[0].k[0], truth.k[0]);
  CHECK_NEAR(p.cams[0].fx, truth.fx, 1.5);
  CHECK_NEAR(p.cams[0].cx, truth.cx, 1.5);
  CHECK_NEAR(p.cams[0].k[0], truth.k[0], 0.02);
}

TEST(rotation_averaging_survives_outliers) {
  Rng g(49);
  for (double outliers : {0.0, 0.2}) {
    double worst = 0;
    for (int it = 0; it < 10; ++it) {
      const int n = 30;
      std::vector<Mat3> gt;
      for (int i = 0; i < n; ++i) gt.push_back(randomRotation(g));
      std::vector<RelRot> e;
      for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
          if (g.uniform() > 0.5 && j != i + 1) continue;
          const bool bad = j != i + 1 && g.uniform() < outliers;
          e.push_back({i, j, bad ? randomRotation(g) : expSO3(randomVec(g, 0.005)) * gt[j] * gt[i].t()});
        }
      const auto R = averageRotations(n, e);
      const Mat3 a = R[0].t() * gt[0];
      for (int i = 0; i < n; ++i) worst = std::max(worst, rotationAngle(R[i] * a, gt[i]));
    }
    NOTE("%.0f%% wrong edges: largest error %.4f rad (edge noise 0.005 per axis)", 100 * outliers, worst);
    CHECK_LT(worst, 0.02);
  }
}

TEST(pose_graph_loop_closure) {
  Rng g(50);
  const int n = 40;
  std::vector<Pose> gt, est;
  for (int i = 0; i < n; ++i) {
    const double a = 2 * M_PI * i / n;
    gt.push_back(lookAt(vec3(5 * std::cos(a), 0, 5 * std::sin(a)), vec3(5 * std::cos(a + 0.5), 0, 5 * std::sin(a + 0.5))));
  }
  std::vector<PoseEdge> e;
  est.push_back(gt[0]);
  for (int i = 1; i < n; ++i) {
    const Pose rel = gt[i] * gt[i - 1].inverse();
    const Pose noisy{expSO3(vec3(0.001, 0.008, 0) + randomVec(g, 0.002)) * rel.R, rel.t * 1.02 + randomVec(g, 0.005)};
    e.push_back({i - 1, i, noisy, 1});
    est.push_back(noisy * est.back());
  }
  auto ate = [&](const std::vector<Pose> &p) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += std::pow((p[i].centre() - gt[i].centre()).norm(), 2) / n;
    return std::sqrt(s);
  };
  const double before = ate(est);
  e.push_back({n - 1, 0, gt[0] * gt[n - 1].inverse(), 10});
  e.push_back({n / 2, 2, gt[2] * gt[n / 2].inverse(), 10});
  optimisePoseGraph(est, e);
  NOTE("trajectory error %.3f before, %.3f after two loop edges", before, ate(est));
  CHECK_LT(ate(est) * 3, before);
}

TEST(sfm_from_rendered_images) {
  Camera c;
  c.fx = c.fy = 330;
  c.cx = 159.5;
  c.cy = 119.5;
  const Scene sc = sceneRoom(7);
  std::vector<SfmImage> im;
  std::vector<Pose> gt;
  for (int i = 0; i < 8; ++i) {
    const double a = -0.42 + 0.12 * i;
    const Pose p = lookAt(vec3(4.2 * std::sin(a), -0.25 + 0.05 * (i % 3), 4.0 - 4.2 * std::cos(a)), vec3(0, 0.3, 4.0));
    gt.push_back(p);
    RenderOptions ro;
    ro.noise = 0.01;
    ro.seed = uint64_t(i) + 1;
    SfmImage s;
    s.cam = c;
    DogParams dp;
    dp.maxCount = 900;
    detectDog(toGray(render(sc, c, p, 320, 240, ro).rgb), dp, s.kp, s.desc);
    im.push_back(std::move(s));
  }
  SfmOptions o;
  const auto pairs = matchAllPairs(im, o);
  const auto r = incrementalSfm(im, pairs, o);
  for (auto &s : r.log) NOTE("%s", s.c_str());
  CHECK(r.ok);
  std::vector<Pose> a, b;
  for (size_t i = 0; i < im.size(); ++i)
    if (r.registered[i]) {
      a.push_back(r.poses[i]);
      b.push_back(gt[i]);
    }
  double rot, pos;
  poseErrors(a, b, rot, pos);
  NOTE("%zu of 8 views registered, largest rotation error %.4f deg, largest centre error %.4f (baseline 3.4)", a.size(), rot * 180 / M_PI, pos);
  CHECK(a.size() == 8);
  CHECK_LT(rot, 0.004);
  CHECK_LT(pos, 0.03);
  CHECK(r.points.size() > 250);
}
