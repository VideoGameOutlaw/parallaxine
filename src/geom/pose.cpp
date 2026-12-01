// Triangulation, absolute pose and alignment.
#include "geom/geom.hpp"
#include <algorithm>

namespace plx {

Vec3 triangulateLinear(const std::vector<Pose> &poses, const Pts2 &x) {
  MatX A(2 * int(x.size()), 4);
  for (int i = 0; i < int(x.size()); ++i)
    for (int e = 0; e < 2; ++e) {
      double n = 0;
      for (int j = 0; j < 4; ++j) {
        const double p = j < 3 ? poses[i].R(e, j) : poses[i].t[e], q = j < 3 ? poses[i].R(2, j) : poses[i].t[2];
        A(2 * i + e, j) = x[i][e] * q - p;
        n += A(2 * i + e, j) * A(2 * i + e, j);
      }
      n = std::sqrt(n) + 1e-300;
      for (int j = 0; j < 4; ++j) A(2 * i + e, j) /= n;
    }
  const VecX v = nullVector(A);
  return vec3(v[0], v[1], v[2]) / v[3];
}

Vec3 triangulateRefine(const std::vector<Pose> &poses, const Pts2 &x, Vec3 X) {
  auto cost = [&](const Vec3 &p) {
    double s = 0;
    for (size_t i = 0; i < x.size(); ++i) {
      const Vec3 q = poses[i] * p;
      if (q[2] <= 1e-9) return 1e300;
      s += (dehom(q) - x[i]).dot(dehom(q) - x[i]);
    }
    return s;
  };
  double c = cost(X), lam = 1e-6;
  for (int it = 0; it < 20 && c < 1e299; ++it) {
    Mat3 A;
    Vec3 g;
    for (size_t i = 0; i < x.size(); ++i) {
      const Vec3 q = poses[i] * X;
      Mat<2, 3> J;
      J(0, 0) = J(1, 1) = 1 / q[2];
      J(0, 2) = -q[0] / (q[2] * q[2]);
      J(1, 2) = -q[1] / (q[2] * q[2]);
      const Mat<2, 3> JR = J * poses[i].R;
      A += JR.t() * JR;
      g -= JR.t() * (dehom(q) - x[i]);
    }
    for (int k = 0; k < 3; ++k) A(k, k) *= 1 + lam;
    if (std::abs(det(A)) < 1e-300) break;
    const Vec3 n = X + inverse(A) * g;
    const double nc = cost(n);
    if (nc < c) {
      const bool done = c - nc < 1e-15 * c;
      X = n;
      c = nc;
      lam *= 0.1;
      if (done) break;
    } else {
      lam = std::max(1e-6, lam * 10);
      if (lam > 1e3) break;
    }
  }
  return X;
}

void optimalCorrection(const Mat3 &F0, const Vec2 &a, const Vec2 &b, Vec2 &oa, Vec2 &ob) {
  // Move both points to the origin, rotate the epipoles onto the x axis, then minimise over the pencil.
  Mat3 Ta = Mat3::identity(), Tb = Mat3::identity();
  Ta(0, 2) = a[0]; Ta(1, 2) = a[1];
  Tb(0, 2) = b[0]; Tb(1, 2) = b[1];
  Mat3 F = Tb.t() * F0 * Ta;
  const Svd3 s = svd3(F);
  Vec3 e = col(s.v, 2), f = col(s.u, 2);
  e = e / std::hypot(e[0], e[1]);
  f = f / std::hypot(f[0], f[1]);
  Mat3 R = Mat3::identity(), Q = Mat3::identity();
  R(0, 0) = e[0]; R(0, 1) = e[1]; R(1, 0) = -e[1]; R(1, 1) = e[0];
  Q(0, 0) = f[0]; Q(0, 1) = f[1]; Q(1, 0) = -f[1]; Q(1, 1) = f[0];
  F = Q * F * R.t();
  F = F / F.norm();
  const double f1 = e[2], f2 = f[2], A = F(1, 1), B = F(1, 2), C = F(2, 1), D = F(2, 2);
  auto pm = [](const VecX &x, const VecX &y) {
    VecX r(x.size() + y.size() - 1, 0.0);
    for (size_t i = 0; i < x.size(); ++i)
      for (size_t j = 0; j < y.size(); ++j) r[i + j] += x[i] * y[j];
    return r;
  };
  // g(t) = t((at+b)^2 + f'^2 (ct+d)^2)^2 - (ad-bc)(1+f^2 t^2)^2 (at+b)(ct+d)
  const VecX l{B, A}, m{D, C};
  VecX q = pm(l, l), mm = pm(m, m);
  for (int i = 0; i < 3; ++i) q[i] += f2 * f2 * mm[i];
  VecX g = pm({0, 1}, pm(q, q));
  const VecX w{1, 0, f1 * f1};
  const VecX h = pm(pm(w, w), pm(l, m));
  g.resize(std::max(g.size(), h.size()), 0.0);
  for (size_t i = 0; i < h.size(); ++i) g[i] -= (A * D - B * C) * h[i];
  auto cost = [&](double t) {
    const double u = A * t + B, v = C * t + D;
    return t * t / (1 + f1 * f1 * t * t) + v * v / (u * u + f2 * f2 * v * v);
  };
  double best = A * A + f2 * f2 * C * C > 0 ? 1 / std::max(f1 * f1, 1e-300) + C * C / (A * A + f2 * f2 * C * C) : 1e300, bt = 0;
  bool atInf = true;
  for (double t : realRootsInterlace(g)) {
    const double c = cost(t);
    if (c < best) {
      best = c;
      bt = t;
      atInf = false;
    }
  }
  // closest points to the origin on the two epipolar lines
  const Vec3 la = atInf ? vec3(f1, 0, -1) : vec3(bt * f1, 1, -bt);
  const Vec3 lb = atInf ? vec3(-f2 * C, A, C) : vec3(-f2 * (C * bt + D), A * bt + B, C * bt + D);
  auto foot = [](const Vec3 &k) { return vec3(-k[0] * k[2], -k[1] * k[2], k[0] * k[0] + k[1] * k[1]); };
  oa = dehom(Ta * (R.t() * foot(la)));
  ob = dehom(Tb * (Q.t() * foot(lb)));
}

std::optional<Similarity> alignPoints(const Pts3 &from, const Pts3 &to, bool withScale) {
  if (from.size() < 3) return std::nullopt;
  Vec3 ma, mb;
  for (size_t i = 0; i < from.size(); ++i) {
    ma += from[i];
    mb += to[i];
  }
  ma = ma / double(from.size());
  mb = mb / double(from.size());
  Mat3 S;
  double va = 0;
  for (size_t i = 0; i < from.size(); ++i) {
    S += outer(to[i] - mb, from[i] - ma);
    va += (from[i] - ma).dot(from[i] - ma);
  }
  const Svd3 d = svd3(S);
  if (!(d.s[1] > 1e-9 * d.s[0])) return std::nullopt;
  const double sg = det(d.u) * det(d.v) < 0 ? -1 : 1;
  Similarity r;
  r.R = d.u * diag3(1, 1, sg) * d.v.t();
  if (withScale) r.s = (d.s[0] + d.s[1] + sg * d.s[2]) / va;
  r.t = mb - r.R * ma * r.s;
  return r;
}
Mat3 wahba(const Pts3 &from, const Pts3 &to) {
  Mat3 S;
  for (size_t i = 0; i < from.size(); ++i) S += outer(to[i], from[i]);
  return nearestRotation(S);
}

std::vector<Pose> p3p(const Vec3 rays[3], const Vec3 X[3]) {
  // Grunert's quartic in v = s3/s1; each root is completed with every consistent u = s2/s1 and the
  // three depths are polished on the law-of-cosines equations.
  Vec3 j[3];
  for (int i = 0; i < 3; ++i) j[i] = normalized(rays[i]);
  const double a2 = (X[1] - X[2]).dot(X[1] - X[2]), b2 = (X[0] - X[2]).dot(X[0] - X[2]), c2 = (X[0] - X[1]).dot(X[0] - X[1]);
  if (cross(X[1] - X[0], X[2] - X[0]).norm() < 1e-10 * std::sqrt(b2 * c2)) return {};
  const double ca = j[1].dot(j[2]), cb = j[0].dot(j[2]), cg = j[0].dot(j[1]);
  const double p = (a2 - c2) / b2, q = (a2 + c2) / b2, cb2 = c2 / b2, ab2 = a2 / b2;
  const VecX poly{(1 + p) * (1 + p) - 4 * ab2 * cg * cg,
                  4 * (-p * (1 + p) * cb + 2 * ab2 * cg * cg * cb - (1 - q) * ca * cg),
                  2 * (p * p - 1 + 2 * p * p * cb * cb + 2 * (1 - cb2) * ca * ca - 4 * q * ca * cb * cg + 2 * (1 - ab2) * cg * cg),
                  4 * (p * (1 - p) * cb - (1 - q) * ca * cg + 2 * cb2 * ca * ca * cb),
                  (p - 1) * (p - 1) - 4 * cb2 * ca * ca};
  std::vector<Pose> out;
  std::vector<Vec3> found;
  auto attempt = [&](double u, double v) {
    const double den = 1 + v * v - 2 * v * cb;
    if (!(den > 1e-14) || !(v > 0) || !(u > 0)) return;
    Vec3 s = vec3(1, u, v) * std::sqrt(b2 / den);
    double res = 1e300;
    for (int it = 0; it < 30; ++it) {
      const Vec3 f = vec3(s[1] * s[1] + s[2] * s[2] - 2 * s[1] * s[2] * ca - a2, s[0] * s[0] + s[2] * s[2] - 2 * s[0] * s[2] * cb - b2,
                          s[0] * s[0] + s[1] * s[1] - 2 * s[0] * s[1] * cg - c2);
      const double r = std::abs(f[0]) / a2 + std::abs(f[1]) / b2 + std::abs(f[2]) / c2;
      if (it > 2 && r >= res && r < 1e-12) break;
      res = r;
      if (r < 1e-16) break;
      Mat3 J;
      J(0, 1) = 2 * s[1] - 2 * s[2] * ca; J(0, 2) = 2 * s[2] - 2 * s[1] * ca;
      J(1, 0) = 2 * s[0] - 2 * s[2] * cb; J(1, 2) = 2 * s[2] - 2 * s[0] * cb;
      J(2, 0) = 2 * s[0] - 2 * s[1] * cg; J(2, 1) = 2 * s[1] - 2 * s[0] * cg;
      if (std::abs(det(J)) < 1e-300) break;
      const Vec3 d = inverse(J) * f;
      if (!(d.norm() < 0.3 * s.norm())) break;  // stay with this root
      s -= d;
    }
    if (!(res < 1e-9) || s[0] <= 0 || s[1] <= 0 || s[2] <= 0) return;
    for (const Vec3 &o : found)
      if ((o - s).norm() < 1e-6 * s.norm()) return;
    found.push_back(s);
    const auto al = alignPoints({X[0], X[1], X[2]}, {j[0] * s[0], j[1] * s[1], j[2] * s[2]}, false);
    if (al) out.push_back({al->R, al->t});
  };
  std::vector<double> vs = realRootsInterlace(poly);
  // near-double roots can be lost to rounding: the minima of |quartic| are tried as well
  VecX d1{poly[1], 2 * poly[2], 3 * poly[3], 4 * poly[4]};
  for (double v : realRootsInterlace(d1)) {
    double scale = 0, pw = 1;
    for (double c : poly) {
      scale += std::abs(c) * pw;
      pw *= std::abs(v);
    }
    if (std::abs(polyEval(poly, v)) < 1e-9 * scale) vs.push_back(v);
  }
  for (double v : vs) {
    const double den = 2 * (cg - v * ca);
    if (std::abs(den) > 1e-9) attempt(((p - 1) * v * v - 2 * p * cb * v + 1 + p) / den, v);
    // u from 1 + u^2 - 2 u cos(gamma) = c^2/s1^2
    const double k = 1 - cb2 * (1 + v * v - 2 * v * cb), disc = cg * cg - k;
    for (double sg : {-1.0, 1.0})
      if (disc > -1e-9) {
        const double u = cg + sg * std::sqrt(std::max(0.0, disc));
        const double e = u * u + v * v - 2 * u * v * ca - ab2 * (1 + v * v - 2 * v * cb);
        if (std::abs(e) < 1e-4 * (u * u + v * v + 1)) attempt(u, v);
      }
  }
  return out;
}

std::vector<Pose> pnpAll(const Pts3 &X, const Pts2 &x) {
  const int n = int(X.size());
  if (n < 4) return {};
  // cost = sum |(I - ray) (R X + t)|^2 with t eliminated: r^T Omega r, r = vec(R) by rows (SQPnP form)
  Vec3 mean;
  for (auto &p : X) mean += p;
  mean = mean / double(n);
  double scale = 0;
  for (auto &p : X) scale += (p - mean).norm();
  scale /= n;
  if (!(scale > 0)) return {};
  Mat3 SQ;
  Mat<3, 9> SQA;
  std::vector<Mat3> Q(size_t(n), Mat3{});
  std::vector<Mat<3, 9>> A(size_t(n), Mat<3, 9>{});
  for (int i = 0; i < n; ++i) {
    const double u = x[i][0], v = x[i][1];
    Q[i].a = {1, 0, -u, 0, 1, -v, -u, -v, u * u + v * v};
    const Vec3 p = (X[i] - mean) / scale;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) A[i](r, 3 * r + c) = p[c];
    SQ += Q[i];
    SQA += Q[i] * A[i];
  }
  if (std::abs(det(SQ)) < 1e-14) return {};
  const Mat<3, 9> P = -(inverse(SQ) * SQA);
  MatX Om(9, 9);
  for (int i = 0; i < n; ++i) {
    const Mat<3, 9> B = A[i] + P;
    const Mat<9, 9> o = B.t() * Q[i] * B;
    for (int k = 0; k < 81; ++k) Om.a[k] += o[k];
  }
  VecX w;
  MatX V;
  symEig(Om, w, V);
  auto cost = [&](const Mat3 &R) {
    double s = 0;
    for (int a = 0; a < 9; ++a)
      for (int b = 0; b < 9; ++b) s += R[a] * Om(a, b) * R[b];
    return s;
  };
  struct Cand { Mat3 R; double c; Pose p; };
  std::vector<Cand> cands;
  auto descend = [&](Mat3 R) {
    double c = cost(R), lam = 1e-3;
    const double top = std::max(w[8], 1e-30);
    for (int it = 0; it < 60; ++it) {
      Mat<9, 3> J;
      for (int k = 0; k < 3; ++k) {
        Vec3 e;
        e[k] = 1;
        const Mat3 d = skew(e) * R;
        for (int a = 0; a < 9; ++a) J(a, k) = d[a];
      }
      Mat<9, 1> g;
      for (int a = 0; a < 9; ++a)
        for (int b = 0; b < 9; ++b) g[a] += Om(a, b) * R[b];
      Mat3 H;
      Vec3 b;
      for (int k = 0; k < 3; ++k) {
        for (int a = 0; a < 9; ++a) b[k] -= J(a, k) * g[a];
        for (int l = 0; l < 3; ++l)
          for (int a = 0; a < 9; ++a)
            for (int q = 0; q < 9; ++q) H(k, l) += J(a, k) * Om(a, q) * J(q, l);
      }
      // exact second-order term of exp: 0.5 (d d^T sym - |d|^2 I) R against the gradient
      Mat3 G;
      for (int a = 0; a < 9; ++a) G[a] = g[a];
      const Mat3 M = G * R.t();
      const double tr = M.trace();
      Mat3 H2 = H + (M + M.t()) * 0.5 - Mat3::identity() * tr;
      bool ok = false;
      for (int tries = 0; tries < 8 && !ok; ++tries) {
        MatX L(3, 3);
        for (int a = 0; a < 9; ++a) L.a[a] = (it < 2 ? H : H2)[a];
        for (int k = 0; k < 3; ++k) L(k, k) += lam * top;
        VecX d;
        if (solveCholesky(L, {b[0], b[1], b[2]}, d)) {
          const Mat3 N = expSO3(vec3(d[0], d[1], d[2])) * R;
          const double nc = cost(N);
          if (nc <= c) {
            ok = true;
            R = N;
            c = nc;
            lam = std::max(lam * 0.1, 1e-15);
            if (std::abs(d[0]) + std::abs(d[1]) + std::abs(d[2]) < 1e-14) it = 1000;
          }
        }
        if (!ok) lam *= 10;
      }
      if (!ok) break;
    }
    Cand k;
    k.R = R;
    k.c = c;
    Mat<9, 1> r;
    for (int a = 0; a < 9; ++a) r[a] = R[a];
    k.p.R = R;
    k.p.t = P * r * scale - R * mean;
    int front = 0;
    for (auto &q : X) front += (k.p * q)[2] > 0;
    if (front < n) return;
    for (const Cand &o : cands)
      if (rotationAngle(o.R, R) < 1e-5) return;
    cands.push_back(k);
  };
  for (int e = 0; e < 9; ++e)
    for (double sg : {1.0, -1.0}) {
      Mat3 M;
      for (int a = 0; a < 9; ++a) M[a] = sg * V(a, e);
      descend(nearestRotation(M));
    }
  Rng g(7);
  for (int k = 0; k < 12; ++k) descend(randomRotation(g));
  std::stable_sort(cands.begin(), cands.end(), [](auto &a, auto &b) { return a.c < b.c; });
  std::vector<Pose> out;
  for (auto &c : cands) out.push_back(c.p);
  return out;
}

Pose refinePose(const Pose &p0, const Pts3 &X, const Pts2 &x) {
  Pose p = p0;
  auto cost = [&](const Pose &q) {
    double s = 0;
    for (size_t i = 0; i < X.size(); ++i) {
      const Vec3 c = q * X[i];
      if (c[2] <= 1e-9) return 1e300;
      const Vec2 d = dehom(c) - x[i];
      s += d.dot(d);
    }
    return s;
  };
  double c = cost(p), lam = 1e-5;
  for (int it = 0; it < 30 && c < 1e299; ++it) {
    MatX A(6, 6);
    VecX g(6, 0.0);
    for (size_t i = 0; i < X.size(); ++i) {
      const Vec3 rx = p.R * X[i], q = rx + p.t;
      const double iz = 1 / q[2];
      Mat<2, 3> J;
      J(0, 0) = J(1, 1) = iz;
      J(0, 2) = -q[0] * iz * iz;
      J(1, 2) = -q[1] * iz * iz;
      const Mat<2, 3> Jr = -(J * skew(rx));
      double row[2][6];
      for (int e = 0; e < 2; ++e)
        for (int k = 0; k < 3; ++k) {
          row[e][k] = Jr(e, k);
          row[e][3 + k] = J(e, k);
        }
      const Vec2 r = dehom(q) - x[i];
      for (int e = 0; e < 2; ++e)
        for (int k = 0; k < 6; ++k) {
          g[k] -= row[e][k] * r[e];
          for (int l = 0; l < 6; ++l) A(k, l) += row[e][k] * row[e][l];
        }
    }
    for (int k = 0; k < 6; ++k) A(k, k) *= 1 + lam;
    VecX d;
    if (!solveCholesky(A, g, d)) break;
    const Pose n{expSO3(vec3(d[0], d[1], d[2])) * p.R, p.t + vec3(d[3], d[4], d[5])};
    const double nc = cost(n);
    if (nc < c) {
      const bool done = c - nc < 1e-14 * c;
      p = n;
      c = nc;
      lam *= 0.1;
      if (done) break;
    } else {
      lam = std::max(1e-6, lam * 10);
      if (lam > 1e4) break;
    }
  }
  return p;
}
}  // namespace plx
