#include "geom/geom.hpp"
#include "test.hpp"
#include <algorithm>
#include <complex>
using namespace plx;

namespace {
struct TwoView { Pose p; Pts3 X; Pts2 a, b; };
TwoView makeTwoView(Rng &g, int n, bool planar = false) {
  for (;;) {
    TwoView v;
    v.p.R = expSO3(randomVec(g, 0.25));
    v.p.t = randomUnit(g);
    const Vec3 nrm = normalized(Vec3{{g.uniform(-.5, .5), g.uniform(-.5, .5), 1}});
    for (int i = 0; i < n; ++i) {
      Vec3 X = Vec3{{g.uniform(-2, 2), g.uniform(-2, 2), g.uniform(3, 8)}};
      if (planar) X[2] = (5 - nrm[0] * X[0] - nrm[1] * X[1]) / nrm[2];
      if ((v.p * X)[2] < 0.5) break;
      v.X.push_back(X);
      v.a.push_back(dehom(X));
      v.b.push_back(dehom(v.p * X));
    }
    if (int(v.X.size()) == n) return v;
  }
}
double dirDiff(const Mat3 &a, const Mat3 &b) {
  const Mat3 u = a / a.norm(), v = b / b.norm();
  return std::min((u - v).norm(), (u + v).norm());
}
double median(std::vector<double> v) {
  std::nth_element(v.begin(), v.begin() + long(v.size() / 2), v.end());
  return v[v.size() / 2];
}
}  // namespace

TEST(homography_exact_and_degenerate) {
  Rng g(11);
  double worst = 0;
  for (int it = 0; it < 2000; ++it) {
    Mat3 H = Mat3::identity();
    for (int i = 0; i < 9; ++i) H[i] += g.normal() * 0.2;
    H(2, 2) += 1;
    Pts2 a, b;
    const int n = 4 + g.below(6);
    for (int i = 0; i < n; ++i) {
      a.push_back(Vec2{{g.uniform(-1, 1), g.uniform(-1, 1)}});
      b.push_back(dehom(H * hom(a.back())));
    }
    const auto r = homographyDlt(a, b);
    CHECK(r.has_value());
    if (!r) continue;
    double e = 0;
    for (int i = 0; i < n; ++i) e = std::max(e, std::sqrt(transfer2(*r, a[i], b[i])));
    worst = std::max(worst, e / (1 + b[0].norm()));
    // collinear input must be refused
    Pts2 l, m;
    for (int i = 0; i < n; ++i) {
      const double s = g.uniform(-1, 1);
      l.push_back(vec2(0.3 + s, 0.1 + 2 * s));
      m.push_back(dehom(H * hom(l.back())));
    }
    CHECK(!homographyDlt(l, m).has_value());
  }
  CHECK_LT(worst, 1e-6);
  NOTE("2000 random homographies, largest transfer error %.2e", worst);
}

TEST(fundamental_7_and_8_point) {
  Rng g(12);
  int hit = 0, roots = 0, dense = 0, missed = 0;
  std::vector<double> e8;
  for (int it = 0; it < 2000; ++it) {
    const TwoView v = makeTwoView(g, 12);
    const Mat3 E = essentialOf(v.p);
    const auto f8 = fundamental8(v.a, v.b);
    e8.push_back(dirDiff(*f8, E));
    const Pts2 a(v.a.begin(), v.a.begin() + 7), b(v.b.begin(), v.b.begin() + 7);
    const auto f7 = fundamental7(a, b);
    double best = 1;
    for (const Mat3 &F : f7) {
      best = std::min(best, dirDiff(F, E));
      CHECK_LT(std::abs(det(F)), 1e-10);
      for (int i = 0; i < 7; ++i) CHECK_LT(std::abs(hom(b[i]).dot(F * hom(a[i]))), 1e-9);
    }
    hit += best < 1e-5;
    roots += int(f7.size());
    if (it < 500) {
      // independent dense search: sign changes of the determinant around the projective pencil
      MatX Q(7, 9);
      for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 9; ++j) Q(i, j) = hom(b[i])[j / 3] * hom(a[i])[j % 3];
      const MatX N = nullspaceRows(Q);
      auto dt = [&](double th) {
        Mat3 M;
        for (int j = 0; j < 9; ++j) M[j] = std::cos(th) * N(0, j) + std::sin(th) * N(1, j);
        return det(M);
      };
      int n = 0;
      double prev = dt(0);
      for (int k = 1; k <= 20000; ++k) {
        const double d = dt(M_PI * k / 20000);
        n += (d > 0) != (prev > 0);
        prev = d;
      }
      dense += n;
      missed += n > int(f7.size());
    }
  }
  CHECK(hit >= 1998);
  CHECK(missed == 0);
  CHECK_LT(median(e8), 1e-11);
  NOTE("7-point: truth among the roots %d/2000, %.2f roots on average; dense pencil search found %d, missed by solver %d; 8-point median error %.1e",
       hit, roots / 2000.0, dense, missed, median(e8));
}

TEST(essential_5_point_truth_and_constraints) {
  Rng g(13);
  int hit = 0, near = 0, total = 0;
  std::vector<double> err;
  const int N = 5000;
  for (int it = 0; it < N; ++it) {
    const TwoView v = makeTwoView(g, 5, it % 5 == 4);
    const auto sols = essential5(v.a, v.b);
    double best = 2;
    for (const Mat3 &E : sols) {
      best = std::min(best, dirDiff(E, essentialOf(v.p)));
      for (int i = 0; i < 5; ++i) CHECK_LT(std::abs(hom(v.b[i]).dot(E * hom(v.a[i]))), 1e-10);
      const Svd3 s = svd3(E);
      CHECK_LT(std::abs(s.s[0] - s.s[1]) + s.s[2], 1e-5);
    }
    err.push_back(best);
    hit += best < 1e-6;
    near += best < 1e-3;
    total += int(sols.size());
    CHECK(sols.size() <= 10);
  }
  NOTE("truth within 1e-6 in %d/%d, within 1e-3 in %d, mean roots %.2f, median error %.1e", hit, N, near, double(total) / N, median(err));
  CHECK(hit > N * 0.995);
  CHECK_LT(median(err), 1e-11);
}

TEST(essential_5_point_finds_every_root_of_a_numeric_search) {
  // Gauss-Newton on the manifold of essential matrices from many random starts finds the isolated
  // solutions without any elimination; the solver must report each of them.
  Rng g(14);
  int found = 0, missing = 0, even = 0;
  for (int it = 0; it < 120; ++it) {
    const TwoView v = makeTwoView(g, 5);
    std::vector<Mat3> num;
    for (int s = 0; s < 150; ++s) {
      Mat3 R = randomRotation(g);
      Vec3 t = randomUnit(g);
      double last = 1e9;
      for (int k = 0; k < 40; ++k) {
        MatX J(5, 5);
        VecX r(5);
        const Vec3 u = normalized(cross(t, std::abs(t[0]) < 0.8 ? vec3(1, 0, 0) : vec3(0, 1, 0))), w = cross(t, u);
        last = 0;
        for (int i = 0; i < 5; ++i) {
          const Vec3 q = hom(v.b[i]), ra = R * hom(v.a[i]);
          r[i] = -q.dot(cross(t, ra));
          last += r[i] * r[i];
          const Vec3 m = cross(q, t);  // q . (t x x) = x . (q x t)
          const Vec3 dr = cross(ra, m);
          for (int d = 0; d < 3; ++d) J(i, d) = dr[d];
          J(i, 3) = q.dot(cross(u, ra));
          J(i, 4) = q.dot(cross(w, ra));
        }
        VecX d;
        if (!solveLU(J, r, d)) break;
        double n = 0;
        for (double x : d) n += x * x;
        const double f = n > 0.25 ? 0.5 / std::sqrt(n) : 1;
        R = expSO3(vec3(d[0], d[1], d[2]) * f) * R;
        t = normalized(t + (u * d[3] + w * d[4]) * f);
        if (n < 1e-26) break;
      }
      if (!(last < 1e-22)) continue;
      const Mat3 E = skew(t) * R;
      bool dup = false;
      for (const Mat3 &o : num) dup = dup || dirDiff(o, E) < 1e-5;
      if (!dup) num.push_back(E);
    }
    const auto sols = essential5(v.a, v.b);
    even += sols.size() % 2 == 0;
    for (const Mat3 &E : num) {
      double best = 2;
      for (const Mat3 &s : sols) best = std::min(best, dirDiff(s, E));
      ++found;
      missing += best > 1e-4;
    }
  }
  NOTE("%d roots found numerically, %d missing from the solver; root count even in %d/120", found, missing, even);
  CHECK(found > 300);
  CHECK(missing == 0);
  CHECK(even == 120);
}

TEST(p3p_all_roots) {
  Rng g(15);
  int hit = 0, roots = 0, denseRoots = 0, missed = 0;
  const int N = 5000;
  for (int it = 0; it < N; ++it) {
    Pose p{randomRotation(g), Vec3{{g.uniform(-.5, .5), g.uniform(-.5, .5), g.uniform(3, 6)}}};
    Vec3 X[3], r[3];
    for (int i = 0; i < 3; ++i) {
      X[i] = randomVec(g, 0.8);
      r[i] = normalized(p * X[i]);
      if ((p * X[i])[2] < 0.3) { --i; continue; }
    }
    const auto sols = p3p(r, X);
    double best = 10;
    for (const Pose &s : sols) {
      best = std::min(best, rotationAngle(s.R, p.R) + (s.t - p.t).norm());
      for (int i = 0; i < 3; ++i) CHECK_LT(cross(normalized(s * X[i]), r[i]).norm(), 1e-6);
    }
    hit += best < 1e-4;
    roots += int(sols.size());
    if (it < 400) {
      // dense search: walk s1, follow both branches of s2 and s3, count sign changes of the third law of cosines
      const double ca = r[1].dot(r[2]), cb = r[0].dot(r[2]), cg = r[0].dot(r[1]);
      const double a2 = std::pow((X[1] - X[2]).norm(), 2), b2 = std::pow((X[0] - X[2]).norm(), 2), c2 = std::pow((X[0] - X[1]).norm(), 2);
      int n = 0;
      double pv[4];
      bool pok[4] = {};
      const double smax = std::min(std::sqrt(c2 / (1 - cg * cg)), std::sqrt(b2 / (1 - cb * cb)));
      for (int k = 1; k < 40000; ++k) {
        const double s1 = smax * k / 40000.0;
        const double d2 = c2 - s1 * s1 * (1 - cg * cg), d3 = b2 - s1 * s1 * (1 - cb * cb);
        for (int br = 0; br < 4; ++br) {
          const double s2 = s1 * cg + ((br & 1) ? 1 : -1) * std::sqrt(std::max(0.0, d2)), s3 = s1 * cb + ((br & 2) ? 1 : -1) * std::sqrt(std::max(0.0, d3));
          const bool ok = d2 > 0 && d3 > 0 && s2 > 0 && s3 > 0;
          const double f = s2 * s2 + s3 * s3 - 2 * s2 * s3 * ca - a2;
          if (ok && pok[br] && (f > 0) != (pv[br] > 0)) ++n;
          pv[br] = f;
          pok[br] = ok;
        }
      }
      denseRoots += n;
      missed += std::max(0, n - int(sols.size()));
    }
  }
  NOTE("truth found %d/%d, mean roots %.2f; dense search %d roots in 400 cases, %d missed by the solver", hit, N, double(roots) / N, denseRoots, missed);
  CHECK(hit >= N - 3);
  CHECK(missed == 0);
  // collinear world points have no finite solution set
  Vec3 X[3] = {vec3(0, 0, 0), vec3(1, 1, 1), vec3(2, 2, 2)}, r[3] = {vec3(0, 0, 1), vec3(0.1, 0, 1), vec3(0.2, 0, 1)};
  CHECK(p3p(r, X).empty());
}

TEST(pnp_global_minimum) {
  Rng g(16);
  int bad = 0, worse = 0, N = 3000;
  std::vector<double> rot;
  for (int it = 0; it < N; ++it) {
    Pose p{randomRotation(g), Vec3{{g.uniform(-.5, .5), g.uniform(-.5, .5), g.uniform(4, 7)}}};
    Pts3 X;
    Pts2 x;
    const int n = 5 + g.below(20), kind = it % 4;
    while (int(X.size()) < n) {
      Vec3 q = randomVec(g, 0.8);
      if (kind == 1) q[2] = 0;             // planar
      if (kind == 2) q = q * 0.2 + vec3(5, 3, 1);  // off-centre cluster
      const Vec3 c0 = p * q;
      (void)c0;
      X.push_back(q);
    }
    if (kind == 2) p.t = vec3(0.1, 0.2, 5) - p.R * vec3(5, 3, 1);
    bool ok = true;
    for (auto &q : X) {
      const Vec3 c = p * q;
      ok = ok && c[2] > 0.3;
      x.push_back(dehom(c) + Vec2{{g.normal(), g.normal()}} * (kind == 3 ? 1e-3 : 0.0));
    }
    if (!ok) continue;
    const auto sol = pnpAll(X, x);
    if (sol.empty()) { ++bad; continue; }
    const double e = rotationAngle(sol[0].R, p.R);
    if (kind != 3) {
      rot.push_back(e);
      bad += e > 1e-4;
    } else {
      const Pose q = refinePose(sol[0], X, x), best = refinePose(p, X, x);
      auto cost = [&](const Pose &s) { double c = 0; for (size_t i = 0; i < X.size(); ++i) c += (dehom(s * X[i]) - x[i]).dot(dehom(s * X[i]) - x[i]); return c; };
      worse += cost(q) > cost(best) * (1 + 1e-6) + 1e-15;
    }
  }
  NOTE("exact data: %d failures, median rotation error %.1e; noisy data: %d of %d worse than the minimum reached from the truth", bad, median(rot), worse, N / 4);
  CHECK(bad <= 3);
  CHECK(worse <= 3);
}

TEST(alignment_recovers_similarity) {
  Rng g(17);
  for (int it = 0; it < 2000; ++it) {
    Similarity s{std::exp(g.normal()), randomRotation(g), randomVec(g, 3)};
    Pts3 a, b;
    for (int i = 0; i < 3 + g.below(10); ++i) {
      a.push_back(randomVec(g));
      if (it % 3 == 0) a.back()[2] = 0;
      b.push_back(s * a.back());
    }
    const auto r = alignPoints(a, b, true);
    CHECK(r.has_value());
    if (!r) continue;
    CHECK_LT(std::abs(r->s / s.s - 1) + rotationAngle(r->R, s.R) + (r->t - s.t).norm() / s.s, 1e-5);
  }
  CHECK(!alignPoints({vec3(0, 0, 0), vec3(1, 0, 0), vec3(2, 0, 0)}, {vec3(0, 0, 0), vec3(0, 1, 0), vec3(0, 2, 0)}, true));
}

TEST(triangulation_optimal_is_a_minimum) {
  Rng g(18);
  int bad = 0;
  double worstE = 0;
  for (int it = 0; it < 2000; ++it) {
    const TwoView v = makeTwoView(g, 1);
    const Mat3 F = essentialOf(v.p);
    const Vec2 a = v.a[0] + Vec2{{g.normal(), g.normal()}} * 0.01, b = v.b[0] + Vec2{{g.normal(), g.normal()}} * 0.01;
    Vec2 oa, ob;
    optimalCorrection(F, a, b, oa, ob);
    worstE = std::max(worstE, std::abs(hom(ob).dot(F * hom(oa))) / (F * hom(oa)).norm());
    const double c = (oa - a).dot(oa - a) + (ob - b).dot(ob - b);
    // dense search over the epipolar pencil: every line through the epipole in image one
    double best = 1e9;
    const Vec3 e = col(svd3(F).v, 2);
    for (int k = 0; k < 4000; ++k) {
      const double th = M_PI * k / 4000;
      const Vec3 dir = vec3(std::cos(th), std::sin(th), 0);
      const Vec3 l = cross(e, dir + vec3(0, 0, 0)), m = F * (std::abs(e[2]) > 1e-9 ? e / e[2] + dir * 1.0 : dir);
      const double da = hom(a).dot(l) / std::hypot(l[0], l[1]), db = hom(b).dot(m) / std::hypot(m[0], m[1]);
      best = std::min(best, da * da + db * db);
    }
    bad += c > best * (1 + 1e-9) + 1e-16;
  }
  NOTE("dense pencil search beats the polynomial optimum in %d of 2000; largest epipolar residual %.1e", bad, worstE);
  CHECK(bad == 0);
  CHECK_LT(worstE, 1e-8);
}

TEST(ransac_homography_fundamental_essential_pnp) {
  Rng g(19);
  int okH = 0, okF = 0, okE = 0, okP = 0, okS = 0;
  for (int it = 0; it < 60; ++it) {
    const int n = 200, out = 80;
    const double f = 600, sig = 0.5 / f;
    const TwoView v = makeTwoView(g, n), pl = makeTwoView(g, n, true);
    auto corrupt = [&](Pts2 p) {
      for (int i = 0; i < n; ++i) p[i] = i < out ? Vec2{{g.uniform(-.7, .7), g.uniform(-.7, .7)}} : p[i] + Vec2{{g.normal(), g.normal()}} * sig;
      return p;
    };
    RansacOptions o;
    o.threshold = 2.5 * sig;
    o.seed = uint64_t(it) + 1;
    const auto h = ransacHomography(pl.a, corrupt(pl.b), o);
    double e = 0;
    for (int i = out; i < n; ++i) e = std::max(e, std::sqrt(transfer2(h.model, pl.a[i], pl.b[i])));
    okH += h.ok && e < 3 * sig;
    const auto ff = ransacFundamental(v.a, corrupt(v.b), o);
    double ef = 0;
    for (int i = out; i < n; ++i) ef += std::sqrt(sampson2(ff.model, v.a[i], v.b[i])) / (n - out);
    okF += ff.ok && ef < sig;
    const auto ee = ransacEssential(v.a, corrupt(v.b), o);
    okE += ee.ok && rotationAngle(ee.model.R, v.p.R) < 0.02 && std::acos(std::min(1.0, ee.model.t.dot(v.p.t))) < 0.1;
    const auto pp = ransacPnp(v.X, corrupt(v.b), o);
    okP += pp.ok && rotationAngle(pp.model.R, v.p.R) < 0.005 && (pp.model.t - v.p.t).norm() < 0.02;
    Similarity s{1.7, randomRotation(g), randomVec(g)};
    Pts3 Y;
    for (int i = 0; i < n; ++i) Y.push_back(i < out ? randomVec(g, 5) : s * v.X[i] + randomVec(g, 0.005));
    o.threshold = 0.03;
    const auto ss = ransacSimilarity(v.X, Y, true, o);
    okS += ss.ok && std::abs(ss.model.s - 1.7) < 0.01 && rotationAngle(ss.model.R, s.R) < 0.01;
  }
  NOTE("40%% outliers, 60 trials each: H %d, F %d, E %d, PnP %d, similarity %d", okH, okF, okE, okP, okS);
  CHECK(okH >= 59);
  CHECK(okF >= 57);
  CHECK(okE >= 57);
  CHECK(okP >= 59);
  CHECK(okS >= 59);
}

TEST(ransac_stopping_rule_is_calibrated) {
  // The chance of drawing at least one clean sample in N trials must be at least the confidence asked for.
  Rng g(20);
  for (int inl : {30, 50, 70}) {
    const int n = 100, m = 4;
    const double N = ransacTrials(inl, n, m, 0.95);
    int success = 0;
    RansacOptions o;
    const int reps = 1500;
    for (int r = 0; r < reps; ++r) {
      o.seed = g.next();
      Sampler s(n, m, o);
      bool ok = false;
      for (int k = 0; k < int(N) && !ok; ++k) {
        const auto &id = s.draw();
        ok = std::all_of(id.begin(), id.end(), [&](int i) { return i < inl; });
      }
      success += ok;
    }
    const double p = double(success) / reps;
    NOTE("inlier ratio %.2f: %d trials, clean sample seen with frequency %.3f", inl / 100.0, int(N), p);
    CHECK_LT(0.95 - 3 * std::sqrt(0.95 * 0.05 / reps), p);
    CHECK_LT(p, 0.985);
  }
  CHECK(ransacTrials(3, 100, 4, 0.99) > 1e100);
  CHECK(ransacTrials(100, 100, 4, 0.99) == 1);
}

TEST(prosac_needs_fewer_samples) {
  Rng g(21);
  double plain = 0, pro = 0;
  for (int it = 0; it < 40; ++it) {
    const TwoView v = makeTwoView(g, 300);
    Pts2 b = v.b;
    std::vector<std::pair<double, int>> q;
    for (int i = 0; i < 300; ++i) {
      const bool bad = i < 180;
      if (bad) b[i] = Vec2{{g.uniform(-.7, .7), g.uniform(-.7, .7)}};
      q.push_back({(bad ? 0.5 : 0.0) + g.uniform(0, 0.8), i});  // informative but imperfect quality
    }
    std::sort(q.begin(), q.end());
    RansacOptions o;
    o.threshold = 2e-3;
    o.seed = uint64_t(it) + 3;
    o.maxIterations = 4000;
    // samples until the first model with 95% of the true inliers
    auto count = [&](const RansacOptions &opt) {
      Sampler s(300, 5, opt);
      for (int k = 1; k <= 4000; ++k) {
        const auto &id = s.draw();
        if (std::all_of(id.begin(), id.end(), [](int i) { return i >= 180; })) return k;
      }
      return 4000;
    };
    plain += count(o);
    for (auto &p : q) o.order.push_back(p.second);
    pro += count(o);
  }
  NOTE("mean samples to the first clean five-tuple: uniform %.1f, PROSAC %.1f", plain / 40, pro / 40);
  CHECK_LT(pro * 3, plain);
}

TEST(degeneracy_is_reported) {
  Rng g(22);
  int planar = 0, pp = 0, gen = 0, ppGood = 0;
  const int N = 30;
  for (int it = 0; it < N; ++it) {
    const double sig = 0.5 / 600;
    RansacOptions o;
    o.threshold = 2.5 * sig;
    o.seed = uint64_t(it) + 1;
    o.maxIterations = 2000;
    auto noisy = [&](Pts2 p) { for (auto &q : p) q += Vec2{{g.normal(), g.normal()}} * sig; return p; };
    TwoView a = makeTwoView(g, 150, true);
    for (int i = 0; i < 30; ++i) { a.a.push_back(Vec2{{g.uniform(-.6, .6), g.uniform(-.6, .6)}}); a.b.push_back(Vec2{{g.uniform(-.6, .6), g.uniform(-.6, .6)}}); }
    planar += fundamentalWithDegeneracy(a.a, noisy(a.b), o).status == DegenResult::planar;
    TwoView b = makeTwoView(g, 150);
    gen += fundamentalWithDegeneracy(b.a, noisy(b.b), o).status == DegenResult::general;
    // 120 points on a plane and 25 off it
    TwoView c = makeTwoView(g, 120, true);
    while (c.X.size() < 145) {
      const Vec3 X = Vec3{{g.uniform(-2, 2), g.uniform(-2, 2), g.uniform(3, 8)}};
      if ((c.p * X)[2] < 0.5) continue;
      c.X.push_back(X);
      c.a.push_back(dehom(X));
      c.b.push_back(dehom(c.p * X));
    }
    const auto r = fundamentalWithDegeneracy(c.a, noisy(c.b), o);
    pp += r.status == DegenResult::planeParallax;
    double e = 0;
    for (size_t i = 120; i < 145; ++i) e += std::sqrt(sampson2(r.F, c.a[i], c.b[i])) / 25;
    ppGood += e < 1.5 * sig;
  }
  NOTE("planar scenes called planar %d/%d, general called general %d/%d, plane+parallax %d/%d with usable F %d", planar, N, gen, N, pp, N, ppGood);
  CHECK(planar >= N - 2);
  CHECK(gen >= N - 2);
  CHECK(pp >= N - 4);
  CHECK(ppGood >= N - 3);
}
