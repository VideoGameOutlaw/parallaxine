#include "core/linalg.hpp"
#include "core/so3.hpp"
#include "test.hpp"
#include <algorithm>
#include <complex>
using namespace plx;

TEST(linalg_svd_reconstructs) {
  Rng g(3);
  double worst = 0, ortho = 0;
  for (int it = 0; it < 300; ++it) {
    const int m = 1 + g.below(14), n = 1 + g.below(14), rank = 1 + g.below(std::min(m, n));
    MatX L(m, rank), R(rank, n);
    for (double &v : L.a) v = g.normal();
    for (double &v : R.a) v = g.normal();
    const MatX A = L * R;
    const Svd s = svd(A);
    const int k = std::min(m, n);
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) {
        double v = 0;
        for (int q = 0; q < k; ++q) v += s.u(i, q) * s.s[q] * s.v(j, q);
        worst = std::max(worst, std::abs(v - A(i, j)));
      }
    const MatX vv = s.v.t() * s.v;
    for (int i = 0; i < vv.r; ++i)
      for (int j = 0; j < vv.c; ++j) ortho = std::max(ortho, std::abs(vv(i, j) - (i == j)));
    for (int q = rank; q < k; ++q) CHECK_LT(s.s[q], 1e-10 * (1 + s.s[0]));
  }
  CHECK_LT(worst, 1e-11);
  CHECK_LT(ortho, 1e-11);
}
TEST(linalg_solvers_agree) {
  Rng g(4);
  for (int it = 0; it < 200; ++it) {
    const int n = 1 + g.below(12), m = n + g.below(10);
    MatX A(m, n);
    VecX x0(n), b(m, 0.0);
    for (double &v : A.a) v = g.normal();
    for (double &v : x0) v = g.normal();
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) b[i] += A(i, j) * x0[j];
    const VecX x = lstsq(A, b);
    for (int j = 0; j < n; ++j) CHECK_NEAR(x[j], x0[j], 1e-7);
    MatX S = A.t() * A;
    for (int j = 0; j < n; ++j) S(j, j) += 1;
    VecX rhs(n, 0.0), c, l;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) rhs[i] += S(i, j) * x0[j];
    CHECK(solveCholesky(S, rhs, c));
    CHECK(solveLU(S, rhs, l));
    for (int j = 0; j < n; ++j) {
      CHECK_NEAR(c[j], x0[j], 1e-9);
      CHECK_NEAR(l[j], x0[j], 1e-9);
    }
    const MatX I = inverseSpd(S) * S;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) CHECK_NEAR(I(i, j), i == j, 1e-9);
  }
}
TEST(poly_sturm_matches_interlacing_and_planted_roots) {
  Rng g(5);
  int total = 0;
  for (int it = 0; it < 4000; ++it) {
    const int nr = g.below(8), nc = g.below(3);
    std::vector<double> roots;
    VecX p{1};
    auto mulBy = [&](const VecX &q) {
      VecX r(p.size() + q.size() - 1, 0.0);
      for (size_t i = 0; i < p.size(); ++i)
        for (size_t j = 0; j < q.size(); ++j) r[i + j] += p[i] * q[j];
      p = r;
    };
    while (int(roots.size()) < nr) {
      const double r = g.uniform(-3, 3);
      bool far = true;
      for (double o : roots) far = far && std::abs(o - r) > 0.15;
      if (!far) continue;
      roots.push_back(r);
      mulBy({-r, 1});
    }
    for (int k = 0; k < nc; ++k) {
      const double re = g.uniform(-2, 2), im = g.uniform(0.3, 2);
      mulBy({re * re + im * im, -2 * re, 1});
    }
    const double s = g.normal() + 3;
    for (double &c : p) c *= s;
    std::sort(roots.begin(), roots.end());
    const auto a = realRootsSturm(p), b = realRootsInterlace(p);
    CHECK(a.size() == roots.size());
    CHECK(b.size() == roots.size());
    if (a.size() != roots.size() || b.size() != roots.size()) continue;
    for (size_t i = 0; i < roots.size(); ++i) {
      CHECK_NEAR(a[i], roots[i], 1e-6);
      CHECK_NEAR(b[i], roots[i], 1e-6);
    }
    CHECK(p.size() < 2 || sturmCount(p, -10, 10) == int(roots.size()));
    total += int(roots.size());
  }
  NOTE("%d planted roots recovered", total);
}
TEST(so3_exp_log_jacobian) {
  Rng g(6);
  double worst = 0, jac = 0;
  for (int it = 0; it < 3000; ++it) {
    double mag = g.uniform(0, 3.14159);
    if (it % 7 == 0) mag = std::pow(10.0, g.uniform(-12, -2));
    if (it % 11 == 0) mag = M_PI - std::pow(10.0, g.uniform(-9, -2));
    const Vec3 w = randomUnit(g) * mag;
    const Mat3 R = expSO3(w);
    CHECK_LT((R * R.t() - Mat3::identity()).norm(), 1e-13);
    worst = std::max(worst, (expSO3(logSO3(R)) - R).norm());
    // left Jacobian: exp(w + d) ~ exp(J d) exp(w), by dual numbers through expSO3T
    V3<Dual<3>> wd;
    for (int i = 0; i < 3; ++i) wd[i] = Dual<3>::var(w[i], i);
    const auto Rd = expSO3T(wd);
    Mat3 J;
    for (int k = 0; k < 3; ++k) {
      Mat3 dR;
      for (int i = 0; i < 9; ++i) dR[i] = Rd[i].d[k];
      const Mat3 S = dR * R.t();
      J(0, k) = S(2, 1);
      J(1, k) = S(0, 2);
      J(2, k) = S(1, 0);
    }
    jac = std::max(jac, (J - leftJacobian(w)).norm());
  }
  CHECK_LT(worst, 1e-9);
  CHECK_LT(jac, 1e-7);
  NOTE("exp(log) %.2e, left Jacobian against dual numbers %.2e", worst, jac);
}
TEST(dual_matches_complex_step) {
  // An independent derivative: f(x + ih).imag / h has no subtraction error.
  auto f = [](auto x, auto y) {
    using std::atan2;
    using std::cos;
    using std::sin;
    using std::sqrt;
    return sin(x * y) / (x + y * y) + sqrt(x * x + y) * cos(x - y);
  };
  Rng g(8);
  for (int it = 0; it < 500; ++it) {
    const double x = g.uniform(0.5, 2), y = g.uniform(0.5, 2), h = 1e-30;
    using C = std::complex<double>;
    const double cx = f(C(x, h), C(y, 0)).imag() / h, cy = f(C(x, 0), C(y, h)).imag() / h;
    const auto d = f(Dual<2>::var(x, 0), Dual<2>::var(y, 1));
    CHECK_NEAR(d.d[0], cx, 1e-13 * (1 + std::abs(cx)));
    CHECK_NEAR(d.d[1], cy, 1e-13 * (1 + std::abs(cy)));
  }
}
