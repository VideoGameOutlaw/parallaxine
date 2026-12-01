#include "geom/geom.hpp"
#include <algorithm>

namespace plx {
namespace {
// Translation and isotropic scale that give zero mean and mean distance sqrt(2).
bool hartley(const Pts2 &p, Mat3 &T, Pts2 &out) {
  Vec2 m;
  for (auto &q : p) m += q;
  m = m / double(p.size());
  double s = 0;
  for (auto &q : p) s += (q - m).norm();
  s /= double(p.size());
  if (!(s > 1e-12)) return false;
  s = std::sqrt(2.0) / s;
  T = diag3(s, s, 1);
  T(0, 2) = -s * m[0];
  T(1, 2) = -s * m[1];
  out.clear();
  for (auto &q : p) out.push_back((q - m) * s);
  return true;
}
MatX epipolarRows(const Pts2 &a, const Pts2 &b) {
  MatX A(int(a.size()), 9);
  for (int i = 0; i < A.r; ++i) {
    const Vec3 u = hom(a[i]), v = hom(b[i]);
    for (int j = 0; j < 9; ++j) A(i, j) = v[j / 3] * u[j % 3];
  }
  return A;
}
Mat3 toMat3(const VecX &v, int off = 0) {
  Mat3 m;
  for (int i = 0; i < 9; ++i) m[i] = v[off + i];
  return m;
}
Mat3 rank2(const Mat3 &F) {
  const Svd3 s = svd3(F);
  return s.u * diag3(s.s[0], s.s[1], 0) * s.v.t();
}
Mat3 unit(const Mat3 &m) { return m / m.norm(); }
}  // namespace

std::optional<Mat3> homographyDlt(const Pts2 &a, const Pts2 &b) {
  Mat3 Ta, Tb;
  Pts2 pa, pb;
  const int n = int(a.size());
  if (n < 4 || !hartley(a, Ta, pa) || !hartley(b, Tb, pb)) return std::nullopt;
  MatX A(2 * n, 9);
  for (int i = 0; i < n; ++i) {
    const Vec3 u = hom(pa[i]);
    for (int j = 0; j < 3; ++j) {
      A(2 * i, j) = u[j];
      A(2 * i, 6 + j) = -pb[i][0] * u[j];
      A(2 * i + 1, 3 + j) = u[j];
      A(2 * i + 1, 6 + j) = -pb[i][1] * u[j];
    }
  }
  const Svd s = svd(A.r >= 9 ? A : [&] {  // pad to square so the null vector is available
    MatX B(9, 9);
    std::copy(A.a.begin(), A.a.end(), B.a.begin());
    return B;
  }());
  if (s.s[7] < 1e-9 * s.s[0]) return std::nullopt;  // collinear or repeated points
  VecX h(9);
  for (int i = 0; i < 9; ++i) h[i] = s.v(i, 8);
  const Mat3 H = inverse(Tb) * toMat3(h) * Ta;
  if (std::abs(det(unit(H))) < 1e-14) return std::nullopt;
  return unit(H);
}

Mat3 refineHomography(const Mat3 &H0, const Pts2 &a, const Pts2 &b) {
  Mat3 Ta, Tb;
  Pts2 pa, pb;
  if (!hartley(a, Ta, pa) || !hartley(b, Tb, pb)) return H0;
  Mat3 H = unit(Tb * H0 * inverse(Ta));
  auto cost = [&](const Mat3 &h) {
    double s = 0;
    for (size_t i = 0; i < pa.size(); ++i) s += transfer2(h, pa[i], pb[i]);
    return s;
  };
  double c = cost(H), lam = 1e-4;
  for (int it = 0; it < 20; ++it) {
    MatX A(9, 9);
    VecX g(9, 0.0);
    for (size_t i = 0; i < pa.size(); ++i) {
      const Vec3 u = hom(pa[i]), q = H * u;
      const double x = q[0] / q[2], y = q[1] / q[2];
      double j[2][9] = {};
      for (int k = 0; k < 3; ++k) {
        j[0][k] = u[k] / q[2];
        j[1][3 + k] = u[k] / q[2];
        j[0][6 + k] = -x * u[k] / q[2];
        j[1][6 + k] = -y * u[k] / q[2];
      }
      const double r[2] = {x - pb[i][0], y - pb[i][1]};
      for (int e = 0; e < 2; ++e)
        for (int k = 0; k < 9; ++k) {
          g[k] -= j[e][k] * r[e];
          for (int l = 0; l < 9; ++l) A(k, l) += j[e][k] * j[e][l];
        }
    }
    const double tr = [&] { double s = 0; for (int k = 0; k < 9; ++k) s += A(k, k); return s / 9; }();
    for (int k = 0; k < 9; ++k)
      for (int l = 0; l < 9; ++l) A(k, l) += tr * H[k] * H[l] + (k == l ? lam * tr : 0);  // fixes the scale
    VecX d;
    if (!solveCholesky(A, g, d)) break;
    Mat3 N = H;
    for (int k = 0; k < 9; ++k) N[k] += d[k];
    N = unit(N);
    const double nc = cost(N);
    if (nc < c) {
      const bool done = c - nc < 1e-14 * c;
      H = N;
      c = nc;
      lam *= 0.2;
      if (done) break;
    } else {
      lam *= 8;
      if (lam > 1e4) break;
    }
  }
  return unit(inverse(Tb) * H * Ta);
}

std::optional<Mat3> fundamental8(const Pts2 &a, const Pts2 &b) {
  Mat3 Ta, Tb;
  Pts2 pa, pb;
  if (a.size() < 8 || !hartley(a, Ta, pa) || !hartley(b, Tb, pb)) return std::nullopt;
  const VecX f = nullVector(epipolarRows(pa, pb));
  return unit(Tb.t() * rank2(toMat3(f)) * Ta);
}

std::vector<Mat3> fundamental7(const Pts2 &a, const Pts2 &b) {
  Mat3 Ta, Tb;
  Pts2 pa, pb;
  if (a.size() != 7 || !hartley(a, Ta, pa) || !hartley(b, Tb, pb)) return {};
  const MatX N = nullspaceRows(epipolarRows(pa, pb));
  const Mat3 A = toMat3(N.a), B = toMat3(N.a, 9);
  // det(t A + B) is a cubic in t, read off four samples.
  const double d0 = det(B), d1 = det(A + B), dm = det(B - A), d3 = det(A);
  const VecX p{d0, 0.5 * (d1 - dm) - d3, 0.5 * (d1 + dm) - d0, d3};
  std::vector<Mat3> out;
  const double scale = std::max({std::abs(p[0]), std::abs(p[1]), std::abs(p[2]), std::abs(p[3])});
  if (std::abs(d3) < 1e-13 * scale) out.push_back(A);
  for (double t : realRootsInterlace(p)) out.push_back(A * t + B);
  for (Mat3 &F : out) F = unit(Tb.t() * F * Ta);
  return out;
}

double sampson2(const Mat3 &F, const Vec2 &a, const Vec2 &b) {
  const Vec3 l = F * hom(a), m = F.t() * hom(b);
  const double e = hom(b).dot(l), d = l[0] * l[0] + l[1] * l[1] + m[0] * m[0] + m[1] * m[1];
  return d > 0 ? e * e / d : e * e;
}
double transfer2(const Mat3 &H, const Vec2 &a, const Vec2 &b) {
  const Vec3 q = H * hom(a);
  const double x = q[0] / q[2] - b[0], y = q[1] / q[2] - b[1];
  const double e = x * x + y * y;
  return std::isfinite(e) ? e : 1e300;
}

namespace {
// Levenberg-Marquardt on signed Sampson residuals for any local parametrisation.
template <class M, int K> M sampsonLm(M x, const Pts2 &a, const Pts2 &b, const std::function<M(const M &, const double *)> &step,
                                      const std::function<Mat3(const M &)> &F) {
  auto resid = [&](const Mat3 &f, size_t i) {
    const Vec3 l = f * hom(a[i]), m = f.t() * hom(b[i]);
    return hom(b[i]).dot(l) / std::sqrt(l[0] * l[0] + l[1] * l[1] + m[0] * m[0] + m[1] * m[1] + 1e-300);
  };
  auto cost = [&](const M &m) {
    const Mat3 f = F(m);
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += resid(f, i) * resid(f, i);
    return s;
  };
  double c = cost(x), lam = 1e-3;
  for (int it = 0; it < 15; ++it) {
    MatX J(int(a.size()), K);
    for (int k = 0; k < K; ++k) {
      double d[K] = {};
      const double h = 1e-6;
      d[k] = h;
      const Mat3 fp = F(step(x, d));
      d[k] = -h;
      const Mat3 fm = F(step(x, d));
      for (size_t i = 0; i < a.size(); ++i) J(int(i), k) = (resid(fp, i) - resid(fm, i)) / (2 * h);
    }
    MatX A(K, K);
    VecX g(K, 0.0);
    const Mat3 f0 = F(x);
    for (size_t i = 0; i < a.size(); ++i) {
      const double r = resid(f0, i);
      for (int k = 0; k < K; ++k) {
        g[k] -= J(int(i), k) * r;
        for (int l = 0; l < K; ++l) A(k, l) += J(int(i), k) * J(int(i), l);
      }
    }
    bool moved = false;
    for (int tries = 0; tries < 6 && !moved; ++tries) {
      MatX B = A;
      for (int k = 0; k < K; ++k) B(k, k) += lam * (A(k, k) + 1e-12);
      VecX d;
      if (solveCholesky(B, g, d)) {
        const M n = step(x, d.data());
        const double nc = cost(n);
        if (nc < c) {
          moved = c - nc > 1e-13 * c;
          x = n;
          c = nc;
          lam = std::max(1e-12, lam * 0.1);
          if (!moved) return x;
        }
      }
      if (!moved) lam *= 10;
    }
    if (!moved) break;
  }
  return x;
}
struct FParam { Mat3 U, V; double s; };
}  // namespace

Mat3 refineFundamental(const Mat3 &F, const Pts2 &a, const Pts2 &b) {
  // F = U diag(1, s, 0) V^T in normalised coordinates: seven local parameters.
  Mat3 Ta, Tb;
  Pts2 pa, pb;
  if (!hartley(a, Ta, pa) || !hartley(b, Tb, pb)) return F;
  const Svd3 d = svd3(inverse(Tb).t() * F * inverse(Ta));
  FParam x{d.u, d.v, d.s[1] / d.s[0]};
  x = sampsonLm<FParam, 7>(
      x, pa, pb,
      [](const FParam &p, const double *e) {
        return FParam{p.U * expSO3(vec3(e[0], e[1], e[2])), p.V * expSO3(vec3(e[3], e[4], e[5])), p.s + e[6]};
      },
      [](const FParam &p) { return p.U * diag3(1, p.s, 0) * p.V.t(); });
  return unit(Tb.t() * (x.U * diag3(1, x.s, 0) * x.V.t()) * Ta);
}
Pose refineEssential(const Pose &p, const Pts2 &a, const Pts2 &b) {
  return sampsonLm<Pose, 5>(
      p, a, b,
      [](const Pose &q, const double *e) {
        const Vec3 ax = std::abs(q.t[0]) < 0.8 ? vec3(1, 0, 0) : vec3(0, 1, 0);
        const Vec3 u = normalized(cross(q.t, ax)), v = cross(q.t, u);
        return Pose{expSO3(vec3(e[0], e[1], e[2])) * q.R, normalized(q.t + u * e[3] + v * e[4])};
      },
      [](const Pose &q) { return essentialOf(q); });
}

std::vector<Pose> decomposeEssential(const Mat3 &E) {
  Svd3 s = svd3(E);
  if (det(s.u) < 0) s.u = -s.u;
  if (det(s.v) < 0) s.v = -s.v;
  Mat3 W;
  W(0, 1) = -1;
  W(1, 0) = 1;
  W(2, 2) = 1;
  const Vec3 t = col(s.u, 2);
  const Mat3 R1 = s.u * W * s.v.t(), R2 = s.u * W.t() * s.v.t();
  return {{R1, t}, {R1, -t}, {R2, t}, {R2, -t}};
}
Pose recoverPose(const Mat3 &E, const Pts2 &a, const Pts2 &b, int *inFront) {
  Pose best;
  int bn = -1;
  for (const Pose &p : decomposeEssential(E)) {
    int n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      // depths from d2 b = d1 R a + t by least squares
      const Vec3 ra = p.R * hom(a[i]), q = hom(b[i]);
      const double A = ra.dot(ra), B = -ra.dot(q), C = q.dot(q), e = -ra.dot(p.t), f = q.dot(p.t), dt = A * C - B * B;
      if (dt > 1e-18 && (C * e - B * f) > 0 && (A * f - B * e) > 0) ++n;
    }
    if (n > bn) {
      bn = n;
      best = p;
    }
  }
  if (inFront) *inFront = bn;
  return best;
}
}  // namespace plx
