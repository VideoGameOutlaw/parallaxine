// Rotations: exponential and logarithm, left Jacobian, rigid poses.
#pragma once
#include "core/dual.hpp"
#include "core/linalg.hpp"
#include "core/rng.hpp"

namespace plx {

template <class T> Mat<3, 3, T> expSO3T(const V3<T> &w) {
  using std::cos;
  using std::sin;
  using std::sqrt;
  const T q = w.dot(w);
  T a, b;
  if (valueOf(q) < 1e-10) {
    a = T(1) - q / T(6);
    b = T(0.5) - q / T(24);
  } else {
    const T th = sqrt(q);
    a = sin(th) / th;
    b = (T(1) - cos(th)) / q;
  }
  Mat<3, 3, T> r;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) r(i, j) = b * w[i] * w[j] + (i == j ? T(1) - b * q : T(0));
  r(0, 1) = r(0, 1) - a * w[2]; r(0, 2) = r(0, 2) + a * w[1]; r(1, 0) = r(1, 0) + a * w[2];
  r(1, 2) = r(1, 2) - a * w[0]; r(2, 0) = r(2, 0) - a * w[1]; r(2, 1) = r(2, 1) + a * w[0];
  return r;
}
inline Mat3 expSO3(const Vec3 &w) { return expSO3T<double>(w); }

inline Vec3 logSO3(const Mat3 &r) {
  const Vec3 v = vec3(r(2, 1) - r(1, 2), r(0, 2) - r(2, 0), r(1, 0) - r(0, 1));
  const double s = 0.5 * v.norm(), c = 0.5 * (r.trace() - 1);
  const double th = std::atan2(s, c);
  if (th < 1e-5) return v * (0.5 + th * th / 12);
  if (s > 1e-4) return v * (0.5 * th / s);
  // Near pi: the axis comes from the symmetric part, its sign from the skew part.
  Mat3 b;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) b(i, j) = 0.5 * (r(i, j) + r(j, i)) - (i == j ? c : 0);
  int k = 0;
  for (int i = 1; i < 3; ++i)
    if (b(i, i) > b(k, k)) k = i;
  Vec3 ax = normalized(col(b, k));
  if (ax.dot(v) < 0) ax = -ax;
  return ax * th;
}
inline Mat3 leftJacobian(const Vec3 &w) {
  const double q = w.dot(w), th = std::sqrt(q);
  double b, c;
  if (th < 1e-4) {
    b = 0.5 - q / 24;
    c = 1.0 / 6 - q / 120;
  } else {
    b = (1 - std::cos(th)) / q;
    c = (th - std::sin(th)) / (q * th);
  }
  const Mat3 k = skew(w);
  return Mat3::identity() + k * b + k * k * c;
}
inline double rotationAngle(const Mat3 &a, const Mat3 &b) { return logSO3(a.t() * b).norm(); }

// World to camera: x_cam = R x + t.
struct Pose {
  Mat3 R = Mat3::identity();
  Vec3 t{};
  Vec3 operator*(const Vec3 &x) const { return R * x + t; }
  Pose operator*(const Pose &o) const { return {R * o.R, R * o.t + t}; }
  Pose inverse() const { return {R.t(), -(R.t() * t)}; }
  Vec3 centre() const { return -(R.t() * t); }
};
inline Pose lookAt(const Vec3 &eye, const Vec3 &target, const Vec3 &up = vec3(0, -1, 0)) {
  const Vec3 z = normalized(target - eye), x = normalized(cross(z, up)), y = cross(z, x);
  Pose p;
  for (int j = 0; j < 3; ++j) {
    p.R(0, j) = x[j];
    p.R(1, j) = y[j];
    p.R(2, j) = z[j];
  }
  p.t = -(p.R * eye);
  return p;
}
inline Vec3 randomVec(Rng &g, double s = 1) { return Vec3{{g.normal() * s, g.normal() * s, g.normal() * s}}; }
inline Vec3 randomUnit(Rng &g) {
  for (;;) {
    const Vec3 v = randomVec(g);
    if (v.norm() > 1e-6) return normalized(v);
  }
}
inline Mat3 randomRotation(Rng &g) {  // uniform, from a random unit quaternion
  double q[4], n = 0;
  for (double &v : q) {
    v = g.normal();
    n += v * v;
  }
  n = std::sqrt(n);
  const double w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n;
  Mat3 r;
  r.a = {1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
         2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
         2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)};
  return r;
}

}  // namespace plx
