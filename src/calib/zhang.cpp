#include "calib/calib.hpp"
#include <algorithm>

namespace plx {

std::optional<Pose> planarPose(const Pts3 &X, const Pts2 &x) {
  Pts2 a;
  for (auto &p : X) a.push_back(vec2(p[0], p[1]));
  auto H = homographyDlt(a, x);
  if (!H) return std::nullopt;
  Vec3 h1 = col(*H, 0), h2 = col(*H, 1), h3 = col(*H, 2);
  double s = 2 / (h1.norm() + h2.norm());
  if (h3[2] < 0) s = -s;
  Mat3 R;
  const Vec3 r1 = h1 * s, r2 = h2 * s, r3 = cross(r1, r2);
  for (int i = 0; i < 3; ++i) {
    R(i, 0) = r1[i];
    R(i, 1) = r2[i];
    R(i, 2) = r3[i];
  }
  return refinePose({nearestRotation(R), h3 * s}, X, x);
}

namespace {
// Closed-form intrinsics with zero skew from the image of the absolute conic (Zhang 2000).
bool zhangInit(const std::vector<Mat3> &Hs, int w, int h, Camera &cam) {
  // principal point at the centre, unknown fx fy: two equations per view
  MatX A(2 * int(Hs.size()), 2);
  VecX b(size_t(A.r), 0.0);
  Mat3 T = Mat3::identity();
  T(0, 2) = -(w - 1) / 2.0;
  T(1, 2) = -(h - 1) / 2.0;
  for (int i = 0; i < int(Hs.size()); ++i) {
    Mat3 H = T * Hs[size_t(i)];
    H = H / H.norm();
    const Vec3 p = col(H, 0), q = col(H, 1);
    A(2 * i, 0) = p[0] * q[0]; A(2 * i, 1) = p[1] * q[1]; b[size_t(2 * i)] = -p[2] * q[2];
    A(2 * i + 1, 0) = p[0] * p[0] - q[0] * q[0]; A(2 * i + 1, 1) = p[1] * p[1] - q[1] * q[1]; b[size_t(2 * i + 1)] = q[2] * q[2] - p[2] * p[2];
  }
  // scale rows so the two unknowns 1/fx^2, 1/fy^2 are of order one
  for (double &v : A.a) v /= double(w) * w;
  const VecX x = lstsq(A, b);
  cam.cx = (w - 1) / 2.0;
  cam.cy = (h - 1) / 2.0;
  if (!(x[0] > 0) || !(x[1] > 0)) return false;
  cam.fx = w / std::sqrt(x[0]);
  cam.fy = w / std::sqrt(x[1]);
  return std::isfinite(cam.fx + cam.fy) && cam.fx < 50.0 * w && cam.fx > 0.05 * w;
}
double costOf(const std::vector<CalibView> &v, const Camera &c, const std::vector<Pose> &p) {
  double s = 0;
  for (size_t i = 0; i < v.size(); ++i)
    for (size_t j = 0; j < v[i].X.size(); ++j) {
      const Vec3 q = p[i] * v[i].X[j];
      if (c.lens != Lens::fisheye && q[2] <= 1e-9) return 1e300;
      const Vec2 d = c.project(q) - v[i].x[j];
      s += d.dot(d);
    }
  return std::isfinite(s) ? s : 1e300;
}
bool initPoses(const std::vector<CalibView> &views, const Camera &c, std::vector<Pose> &poses) {
  poses.clear();
  for (const auto &v : views) {
    Pts2 n;
    Pts3 X;
    for (size_t i = 0; i < v.x.size(); ++i) {
      Vec3 d;
      if (!c.ray(v.x[i], d) || d[2] < 0.05 * d.norm()) continue;
      n.push_back(dehom(d));
      X.push_back(v.X[i]);
    }
    if (n.size() < 6) return false;
    const auto p = planarPose(X, n);
    if (!p) return false;
    poses.push_back(*p);
  }
  return true;
}
void normalEquations(const std::vector<CalibView> &views, const Camera &cam, const std::vector<Pose> &poses, MatX &A, VecX &g) {
  const int m = cam.paramCount(), n = m + 6 * int(views.size());
  A = MatX(n, n);
  g.assign(size_t(n), 0.0);
  for (size_t i = 0; i < views.size(); ++i)
    for (size_t j = 0; j < views[i].X.size(); ++j) {
      const Vec3 rx = poses[i].R * views[i].X[j];
      Mat<2, 3> jx;
      Mat<2, 9> jp;
      const Vec2 r = cam.projectJ(rx + poses[i].t, jx, jp) - views[i].x[j];
      const Mat<2, 3> jr = -(jx * skew(rx));
      std::vector<int> id;
      double row[2][15];
      for (int k = 0; k < m; ++k) {
        id.push_back(k);
        for (int e = 0; e < 2; ++e) row[e][k] = jp(e, k);
      }
      for (int k = 0; k < 6; ++k) {
        id.push_back(m + 6 * int(i) + k);
        for (int e = 0; e < 2; ++e) row[e][m + k] = k < 3 ? jr(e, k) : jx(e, k - 3);
      }
      for (int e = 0; e < 2; ++e)
        for (size_t a = 0; a < id.size(); ++a) {
          g[size_t(id[a])] -= row[e][a] * r[e];
          for (size_t b = 0; b < id.size(); ++b) A(id[a], id[b]) += row[e][a] * row[e][b];
        }
    }
}
double optimise(const std::vector<CalibView> &views, Camera &cam, std::vector<Pose> &poses) {
  double c = costOf(views, cam, poses), lam = 1e-3;
  const int m = cam.paramCount();
  for (int it = 0; it < 80; ++it) {
    MatX A;
    VecX g, d;
    normalEquations(views, cam, poses, A, g);
    bool ok = false;
    double drop = 0;
    for (int tries = 0; tries < 10 && !ok; ++tries) {
      MatX B = A;
      for (int k = 0; k < B.r; ++k) B(k, k) *= 1 + lam;
      if (solveCholesky(B, g, d)) {
        Camera nc = cam;
        auto p = cam.params();
        for (int k = 0; k < m; ++k) p[size_t(k)] += d[size_t(k)];
        nc.setParams(p);
        auto np = poses;
        for (size_t i = 0; i < poses.size(); ++i) {
          const double *e = &d[size_t(m) + 6 * i];
          np[i] = {expSO3(vec3(e[0], e[1], e[2])) * poses[i].R, poses[i].t + vec3(e[3], e[4], e[5])};
        }
        const double cc = costOf(views, nc, np);
        if (cc < c) {
          ok = true;
          drop = (c - cc) / c;
          cam = nc;
          poses = np;
          c = cc;
          lam = std::max(1e-12, lam * 0.1);
        }
      }
      if (!ok) lam *= 10;
    }
    if (!ok || drop < 1e-13) break;
  }
  return c;
}
}  // namespace

Calibration calibrate(const std::vector<CalibView> &views, Lens lens, int w, int h) {
  Calibration out;
  if (views.size() < 3) return out;
  std::vector<Camera> starts;
  Camera c;
  c.lens = lens;
  c.cx = (w - 1) / 2.0;
  c.cy = (h - 1) / 2.0;
  if (lens != Lens::fisheye) {
    std::vector<Mat3> Hs;
    for (const auto &v : views) {
      Pts2 a;
      for (auto &p : v.X) a.push_back(vec2(p[0], p[1]));
      const auto H = homographyDlt(a, v.x);
      if (!H) return out;
      Hs.push_back(*H);
    }
    Camera z = c;
    if (zhangInit(Hs, w, h, z)) starts.push_back(z);
  }
  for (double f : {0.35, 0.55, 0.8, 1.2, 1.8}) {
    Camera s = c;
    s.fx = s.fy = f * w;
    starts.push_back(s);
  }
  // rank the starts by their cost before refinement, refine the best two
  struct Start { Camera cam; std::vector<Pose> poses; double cost; };
  std::vector<Start> ranked;
  for (const Camera &s : starts) {
    Start r{s, {}, 0};
    if (!initPoses(views, s, r.poses)) continue;
    r.cost = costOf(views, s, r.poses);
    ranked.push_back(std::move(r));
  }
  std::stable_sort(ranked.begin(), ranked.end(), [](auto &a, auto &b) { return a.cost < b.cost; });
  double best = 1e300;
  for (size_t i = 0; i < std::min<size_t>(2, ranked.size()); ++i) {
    Start &s = ranked[i];
    const double cc = optimise(views, s.cam, s.poses);
    if (cc < best) {
      best = cc;
      out.cam = s.cam;
      out.poses = s.poses;
    }
  }
  if (best >= 1e299) return out;
  size_t n = 0;
  for (const auto &v : views) n += v.x.size();
  const int m = out.cam.paramCount();
  const double dof = 2.0 * double(n) - m - 6.0 * double(views.size());
  if (dof <= 0) return out;
  out.rms = std::sqrt(best / double(n));
  out.sigma = std::sqrt(best / dof);
  MatX A;
  VecX g;
  normalEquations(views, out.cam, out.poses, A, g);
  const MatX inv = inverseSpd(A);
  if (!inv.r) return out;  // the views do not determine the intrinsics
  out.covariance = MatX(m, m);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < m; ++j) out.covariance(i, j) = inv(i, j) * out.sigma * out.sigma;
  out.ok = true;
  return out;
}

std::optional<Pose> handEye(const std::vector<Pose> &A, const std::vector<Pose> &B) {
  // Park and Martin: log(A) = R_X log(B), then a linear system for the translation.
  Mat3 M;
  for (size_t i = 0; i < A.size(); ++i) M += outer(logSO3(A[i].R), logSO3(B[i].R));
  const Svd3 s = svd3(M);
  if (A.size() < 2 || !(s.s[1] > 1e-6 * s.s[0])) return std::nullopt;  // needs two rotation axes
  Pose X;
  X.R = nearestRotation(M);
  MatX C(3 * int(A.size()), 3);
  VecX d(size_t(C.r), 0.0);
  for (int i = 0; i < int(A.size()); ++i) {
    const Vec3 r = X.R * B[size_t(i)].t - A[size_t(i)].t;
    for (int k = 0; k < 3; ++k) {
      for (int j = 0; j < 3; ++j) C(3 * i + k, j) = A[size_t(i)].R(k, j) - (k == j);
      d[size_t(3 * i + k)] = r[k];
    }
  }
  const VecX t = lstsq(C, d);
  X.t = vec3(t[0], t[1], t[2]);
  return X;
}
}  // namespace plx
