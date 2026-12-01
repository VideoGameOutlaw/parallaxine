#include "render/camera.hpp"

namespace plx {

Vec2 Camera::projectJ(const Vec3 &x, Mat<2, 3> &jx, Mat<2, 9> &jp) const {
  jx = Mat<2, 3>{};
  jp = Mat<2, 9>{};
  if (lens == Lens::fisheye) {
    const double q = x[0] * x[0] + x[1] * x[1], rad = std::sqrt(q), z = x[2];
    double s, dsdr, dsdz, th = 0;
    if (rad < 1e-8) {
      s = 1 / z;
      dsdr = 0;
      dsdz = -1 / (z * z);
    } else {
      th = std::atan2(rad, z);
      const double t2 = th * th;
      const double td = th * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))));
      const double dtd = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])));
      const double n = q + z * z;
      s = td / rad;
      dsdr = (dtd * z / n - s) / rad;
      dsdz = -dtd / n;
      double pw = th * t2;
      for (int i = 0; i < 4; ++i, pw *= t2) {
        jp(0, 4 + i) = fx * x[0] * pw / rad;
        jp(1, 4 + i) = fy * x[1] * pw / rad;
      }
    }
    const double rx = rad > 1e-8 ? x[0] / rad : 0, ry = rad > 1e-8 ? x[1] / rad : 0;
    jx(0, 0) = fx * (s + x[0] * dsdr * rx); jx(0, 1) = fx * x[0] * dsdr * ry; jx(0, 2) = fx * x[0] * dsdz;
    jx(1, 0) = fy * x[1] * dsdr * rx; jx(1, 1) = fy * (s + x[1] * dsdr * ry); jx(1, 2) = fy * x[1] * dsdz;
    jp(0, 0) = s * x[0]; jp(1, 1) = s * x[1];
    jp(0, 2) = jp(1, 3) = 1;
    return vec2(fx * s * x[0] + cx, fy * s * x[1] + cy);
  }
  const double iz = 1 / x[2], a = x[0] * iz, b = x[1] * iz;
  double da = a, db = b, aa = 1, ab = 0, ba = 0, bb = 1;
  if (lens == Lens::radtan) {
    const double q = a * a + b * b, g = 1 + q * (k[0] + q * (k[1] + q * k[4])), dg = k[0] + q * (2 * k[1] + 3 * q * k[4]);
    const double p1 = k[2], p2 = k[3];
    da = a * g + 2 * p1 * a * b + p2 * (q + 2 * a * a);
    db = b * g + p1 * (q + 2 * b * b) + 2 * p2 * a * b;
    aa = g + 2 * a * a * dg + 2 * p1 * b + 6 * p2 * a;
    ab = 2 * a * b * dg + 2 * p1 * a + 2 * p2 * b;
    ba = 2 * a * b * dg + 2 * p1 * a + 2 * p2 * b;
    bb = g + 2 * b * b * dg + 6 * p1 * b + 2 * p2 * a;
    jp(0, 4) = fx * a * q; jp(1, 4) = fy * b * q;
    jp(0, 5) = fx * a * q * q; jp(1, 5) = fy * b * q * q;
    jp(0, 6) = fx * 2 * a * b; jp(1, 6) = fy * (q + 2 * b * b);
    jp(0, 7) = fx * (q + 2 * a * a); jp(1, 7) = fy * 2 * a * b;
    jp(0, 8) = fx * a * q * q * q; jp(1, 8) = fy * b * q * q * q;
  }
  jx(0, 0) = fx * aa * iz; jx(0, 1) = fx * ab * iz; jx(0, 2) = -fx * (aa * a + ab * b) * iz;
  jx(1, 0) = fy * ba * iz; jx(1, 1) = fy * bb * iz; jx(1, 2) = -fy * (ba * a + bb * b) * iz;
  jp(0, 0) = da; jp(1, 1) = db;
  jp(0, 2) = jp(1, 3) = 1;
  return vec2(fx * da + cx, fy * db + cy);
}

bool Camera::ray(const Vec2 &px, Vec3 &dir) const {
  const double mx = (px[0] - cx) / fx, my = (px[1] - cy) / fy;
  if (lens == Lens::pinhole) {
    dir = vec3(mx, my, 1);
    return true;
  }
  if (lens == Lens::fisheye) {
    const double td = std::hypot(mx, my);
    if (td < 1e-12) {
      dir = vec3(0, 0, 1);
      return true;
    }
    double th = td;
    for (int i = 0; i < 30; ++i) {
      const double t2 = th * th;
      const double f = th * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])))) - td;
      const double d = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])));
      if (d < 1e-6) return false;
      const double s = f / d;
      th -= s;
      if (std::abs(s) < 1e-15) break;
    }
    if (!(th > 0 && th < 3.1)) return false;
    dir = vec3(std::sin(th) * mx / td, std::sin(th) * my / td, std::cos(th));
    return true;
  }
  double a = mx, b = my;
  Camera unit = *this;
  unit.fx = unit.fy = 1;
  unit.cx = unit.cy = 0;
  for (int i = 0; i < 40; ++i) {
    Mat<2, 3> j;
    Mat<2, 9> jp;
    const Vec2 p = unit.projectJ(vec3(a, b, 1), j, jp);
    const double ex = p[0] - mx, ey = p[1] - my, dt = j(0, 0) * j(1, 1) - j(0, 1) * j(1, 0);
    if (std::abs(dt) < 1e-9) return false;
    const double sa = (j(1, 1) * ex - j(0, 1) * ey) / dt, sb = (j(0, 0) * ey - j(1, 0) * ex) / dt;
    a -= sa;
    b -= sb;
    if (std::abs(sa) + std::abs(sb) < 1e-15) break;
    if (i == 39 && std::abs(ex) + std::abs(ey) > 1e-9) return false;
  }
  dir = vec3(a, b, 1);
  return std::isfinite(a) && std::isfinite(b);
}

Vec2 normalise(const Camera &c, const Vec2 &px) {
  Vec3 d;
  if (!c.ray(px, d)) return vec2(1e9, 1e9);
  return vec2(d[0] / d[2], d[1] / d[2]);
}

}  // namespace plx
