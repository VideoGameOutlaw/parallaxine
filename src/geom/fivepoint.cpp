// Five-point relative pose (Nister 2004): the ten cubic constraints are reduced by Gauss-Jordan
// elimination to a 3x3 polynomial matrix in z, whose determinant is solved with a Sturm chain.
#include "geom/geom.hpp"
#include <algorithm>

namespace plx {
namespace {
// Monomials x^i y^j z^k with i+j+k <= 3 in Nister's elimination order.
const int kExp[20][3] = {{3, 0, 0}, {0, 3, 0}, {2, 1, 0}, {1, 2, 0}, {2, 0, 1}, {2, 0, 0}, {0, 2, 1}, {0, 2, 0}, {1, 1, 1}, {1, 1, 0},
                         {1, 0, 2}, {1, 0, 1}, {1, 0, 0}, {0, 1, 2}, {0, 1, 1}, {0, 1, 0}, {0, 0, 3}, {0, 0, 2}, {0, 0, 1}, {0, 0, 0}};
struct Table {
  int idx[4][4][4];
  int mul[20][20];
  Table() {
    for (auto &a : idx)
      for (auto &b : a)
        for (int &c : b) c = -1;
    for (int m = 0; m < 20; ++m) idx[kExp[m][0]][kExp[m][1]][kExp[m][2]] = m;
    for (int a = 0; a < 20; ++a)
      for (int b = 0; b < 20; ++b) {
        const int i = kExp[a][0] + kExp[b][0], j = kExp[a][1] + kExp[b][1], k = kExp[a][2] + kExp[b][2];
        mul[a][b] = i + j + k <= 3 ? idx[i][j][k] : -1;
      }
  }
};
const Table kT;
struct Poly {
  double c[20] = {};
  Poly operator+(const Poly &o) const { Poly r; for (int i = 0; i < 20; ++i) r.c[i] = c[i] + o.c[i]; return r; }
  Poly operator-(const Poly &o) const { Poly r; for (int i = 0; i < 20; ++i) r.c[i] = c[i] - o.c[i]; return r; }
  Poly operator*(double s) const { Poly r; for (int i = 0; i < 20; ++i) r.c[i] = c[i] * s; return r; }
  Poly operator*(const Poly &o) const {
    Poly r;
    for (int i = 0; i < 20; ++i)
      if (c[i] != 0)
        for (int j = 0; j < 20; ++j)
          if (o.c[j] != 0 && kT.mul[i][j] >= 0) r.c[kT.mul[i][j]] += c[i] * o.c[j];
    return r;
  }
};
using P1 = std::vector<double>;  // univariate in z, constant first
P1 mul(const P1 &a, const P1 &b) {
  P1 r(a.size() + b.size() - 1, 0.0);
  for (size_t i = 0; i < a.size(); ++i)
    for (size_t j = 0; j < b.size(); ++j) r[i + j] += a[i] * b[j];
  return r;
}
P1 sub(const P1 &a, const P1 &b) {
  P1 r(std::max(a.size(), b.size()), 0.0);
  for (size_t i = 0; i < a.size(); ++i) r[i] += a[i];
  for (size_t i = 0; i < b.size(); ++i) r[i] -= b[i];
  return r;
}
P1 add(const P1 &a, const P1 &b) { return sub(a, mul(b, {-1.0})); }
}  // namespace

namespace {
// Adds the solutions for one basis of the null space; false when some root failed its checks.
bool solveBasis(const MatX &N, std::vector<Mat3> &out) {
  Poly E[3][3];
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) {
      E[r][c].c[12] = N(0, 3 * r + c);  // x
      E[r][c].c[15] = N(1, 3 * r + c);  // y
      E[r][c].c[18] = N(2, 3 * r + c);  // z
      E[r][c].c[19] = N(3, 3 * r + c);  // 1
    }
  MatX A(10, 20);
  int filled = 0;
  auto put = [&](const Poly &p) {
    for (int i = 0; i < 20; ++i) A(filled, i) = p.c[i];
    ++filled;
  };
  put(E[0][0] * (E[1][1] * E[2][2] - E[1][2] * E[2][1]) - E[0][1] * (E[1][0] * E[2][2] - E[1][2] * E[2][0]) +
      E[0][2] * (E[1][0] * E[2][1] - E[1][1] * E[2][0]));
  Poly EEt[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) EEt[i][j] = EEt[i][j] + E[i][k] * E[j][k];
  const Poly half = (EEt[0][0] + EEt[1][1] + EEt[2][2]) * 0.5;
  for (int i = 0; i < 3; ++i) EEt[i][i] = EEt[i][i] - half;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      Poly p;
      for (int k = 0; k < 3; ++k) p = p + EEt[i][k] * E[k][j];
      put(p);
    }
  const MatX cubics = A;
  for (int k = 0; k < 10; ++k) {  // Gauss-Jordan on the ten leading monomials
    int p = k;
    for (int i = k + 1; i < 10; ++i)
      if (std::abs(A(i, k)) > std::abs(A(p, k))) p = i;
    if (std::abs(A(p, k)) < 1e-14) return false;
    if (p != k)
      for (int j = 0; j < 20; ++j) std::swap(A(p, j), A(k, j));
    const double s = 1 / A(k, k);
    for (int j = k; j < 20; ++j) A(k, j) *= s;
    for (int i = 0; i < 10; ++i) {
      if (i == k) continue;
      const double f = A(i, k);
      for (int j = k; j < 20; ++j) A(i, j) -= f * A(k, j);
    }
  }
  P1 B[3][3];
  for (int r = 0; r < 3; ++r) {
    const int e = 4 + 2 * r, f = e + 1;
    B[r][0] = {A(e, 12), A(e, 11) - A(f, 12), A(e, 10) - A(f, 11), -A(f, 10)};
    B[r][1] = {A(e, 15), A(e, 14) - A(f, 15), A(e, 13) - A(f, 14), -A(f, 13)};
    B[r][2] = {A(e, 19), A(e, 18) - A(f, 19), A(e, 17) - A(f, 18), A(e, 16) - A(f, 17), -A(f, 16)};
  }
  const P1 m0 = sub(mul(B[1][1], B[2][2]), mul(B[1][2], B[2][1]));
  const P1 m1 = sub(mul(B[1][0], B[2][2]), mul(B[1][2], B[2][0]));
  const P1 m2 = sub(mul(B[1][0], B[2][1]), mul(B[1][1], B[2][0]));
  const P1 D = add(sub(mul(B[0][0], m0), mul(B[0][1], m1)), mul(B[0][2], m2));
  // The same cubics written with the roles of the null vectors unchanged serve to polish each root.
  auto eval = [&](const double v[3], double r[10], double J[10][3]) {
    double pw[3][4];
    for (int d = 0; d < 3; ++d) {
      pw[d][0] = 1;
      for (int k = 1; k < 4; ++k) pw[d][k] = pw[d][k - 1] * v[d];
    }
    for (int i = 0; i < 10; ++i) {
      r[i] = J[i][0] = J[i][1] = J[i][2] = 0;
      for (int m = 0; m < 20; ++m) {
        const double c = cubics(i, m);
        const int *e = kExp[m];
        r[i] += c * pw[0][e[0]] * pw[1][e[1]] * pw[2][e[2]];
        if (e[0]) J[i][0] += c * e[0] * pw[0][e[0] - 1] * pw[1][e[1]] * pw[2][e[2]];
        if (e[1]) J[i][1] += c * e[1] * pw[0][e[0]] * pw[1][e[1] - 1] * pw[2][e[2]];
        if (e[2]) J[i][2] += c * e[2] * pw[0][e[0]] * pw[1][e[1]] * pw[2][e[2] - 1];
      }
    }
  };
  bool clean = true;
  std::vector<double> roots = realRootsSturm(D);
  const std::vector<double> second = realRootsInterlace(D);
  clean = roots.size() == second.size() && roots.size() % 2 == 0;
  roots.insert(roots.end(), second.begin(), second.end());
  for (double z : roots) {
    Vec3 best;
    Mat3 M;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) M(r, c) = polyEval(B[r][c], z);
    for (int i = 0; i < 3; ++i) {
      const Vec3 c = cross(row(M, i), row(M, (i + 1) % 3)) / (row(M, i).norm() * row(M, (i + 1) % 3).norm() + 1e-300);
      if (c.norm() > best.norm()) best = c;
    }
    if (std::abs(best[2]) < 1e-14 * best.norm()) {
      clean = false;
      continue;
    }
    double v[3] = {best[0] / best[2], best[1] / best[2], z};
    for (int it = 0; it < 4; ++it) {
      double r[10], J[10][3];
      eval(v, r, J);
      Mat3 H;
      Vec3 g;
      for (int i = 0; i < 10; ++i)
        for (int p = 0; p < 3; ++p) {
          g[p] -= J[i][p] * r[i];
          for (int q = 0; q < 3; ++q) H(p, q) += J[i][p] * J[i][q];
        }
      if (std::abs(det(H)) < 1e-300) break;
      const Vec3 d = inverse(H) * g;
      if (!(d.norm() < 0.5 * (1 + vec3(v[0], v[1], v[2]).norm()))) break;
      for (int p = 0; p < 3; ++p) v[p] += d[p];
    }
    Mat3 e;
    for (int i = 0; i < 9; ++i) e[i] = v[0] * N(0, i) + v[1] * N(1, i) + v[2] * N(2, i) + N(3, i);
    e = e / e.norm();
    // keep only matrices that satisfy the essential constraints
    const Mat3 eet = e * e.t(), res = eet * e * 2.0 - e * eet.trace();
    if (!(res.norm() < 1e-9)) {
      clean = false;
      continue;
    }
    bool dup = false;
    for (const Mat3 &o : out) dup = dup || (o - e).norm() < 1e-7 || (o + e).norm() < 1e-7;
    if (!dup) out.push_back(e);
  }
  return clean;
}
}  // namespace

std::vector<Mat3> essential5(const Pts2 &a, const Pts2 &b) {
  if (a.size() != 5 || b.size() != 5) return {};
  MatX Q(5, 9);
  for (int i = 0; i < 5; ++i)
    for (int j = 0; j < 9; ++j) Q(i, j) = hom(b[i])[j / 3] * hom(a[i])[j % 3];
  MatX N = nullspaceRows(Q);
  std::vector<Mat3> out;
  // The elimination is ill conditioned for unlucky bases (a root far out in z). When a root is lost,
  // rotate the basis and take the union.
  for (int attempt = 0; attempt < 4 && !solveBasis(N, out); ++attempt) {
    MatX G(4, 4);
    Rng g(uint64_t(attempt) + 17);
    for (double &v : G.a) v = g.normal();
    N = svd(G).u * N;
  }
  if (out.size() > 10) out.resize(10);
  return out;
}
}  // namespace plx
