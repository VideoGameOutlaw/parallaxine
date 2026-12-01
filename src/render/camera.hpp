// Camera models: pinhole, radial-tangential (Brown) and equidistant fisheye (Kannala-Brandt).
#pragma once
#include "core/so3.hpp"
#include <array>

namespace plx {

enum class Lens { pinhole, radtan, fisheye };

struct Camera {
  Lens lens = Lens::pinhole;
  double fx = 300, fy = 300, cx = 160, cy = 120;
  std::array<double, 5> k{};  // radtan: k1 k2 p1 p2 k3; fisheye: k1 k2 k3 k4 -
  static int distortionCount(Lens l) { return l == Lens::pinhole ? 0 : l == Lens::radtan ? 5 : 4; }
  int paramCount() const { return 4 + distortionCount(lens); }
  std::array<double, 9> params() const { return {fx, fy, cx, cy, k[0], k[1], k[2], k[3], k[4]}; }
  void setParams(const std::array<double, 9> &p) {
    fx = p[0]; fy = p[1]; cx = p[2]; cy = p[3];
    for (int i = 0; i < 5; ++i) k[i] = p[4 + i];
  }
  Mat3 K() const {
    Mat3 m = diag3(fx, fy, 1);
    m(0, 2) = cx;
    m(1, 2) = cy;
    return m;
  }
  // Projection of a camera-frame point with parameters p = {fx fy cx cy k...}.
  template <class T> static Mat<2, 1, T> projectT(Lens lens, const T *p, const V3<T> &x) {
    using std::atan2;
    using std::sqrt;
    Mat<2, 1, T> r;
    if (lens == Lens::fisheye) {
      const T q = x[0] * x[0] + x[1] * x[1];
      T s;  // theta_d / radius
      if (valueOf(q) < 1e-16) {
        s = T(1) / x[2];
      } else {
        const T rad = sqrt(q), th = atan2(rad, x[2]), t2 = th * th;
        s = th * (T(1) + t2 * (p[4] + t2 * (p[5] + t2 * (p[6] + t2 * p[7])))) / rad;
      }
      r[0] = p[0] * s * x[0] + p[2];
      r[1] = p[1] * s * x[1] + p[3];
      return r;
    }
    T a = x[0] / x[2], b = x[1] / x[2];
    if (lens == Lens::radtan) {
      const T q = a * a + b * b, g = T(1) + q * (p[4] + q * (p[5] + q * p[8]));
      const T da = a * g + T(2) * p[6] * a * b + p[7] * (q + T(2) * a * a);
      const T db = b * g + p[6] * (q + T(2) * b * b) + T(2) * p[7] * a * b;
      a = da;
      b = db;
    }
    r[0] = p[0] * a + p[2];
    r[1] = p[1] * b + p[3];
    return r;
  }
  Vec2 project(const Vec3 &x) const {
    const auto p = params();
    return projectT<double>(lens, p.data(), x);
  }
  // Analytic derivative with respect to the point (2x3) and the parameters (2x9, unused columns zero).
  Vec2 projectJ(const Vec3 &x, Mat<2, 3> &jx, Mat<2, 9> &jp) const;
  // Unit-depth ray for a pixel, or a unit vector for the fisheye model. False when Newton fails.
  bool ray(const Vec2 &px, Vec3 &dir) const;
};

// Undistorted, K-normalised image coordinates (x/z, y/z).
Vec2 normalise(const Camera &c, const Vec2 &px);

}  // namespace plx
