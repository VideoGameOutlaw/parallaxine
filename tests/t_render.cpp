#include "render/render.hpp"
#include "core/parallel.hpp"
#include "test.hpp"
using namespace plx;

TEST(render_depth_is_exact_for_every_lens) {
  // depth, pose and lens must agree: projecting the world point behind a pixel returns the pixel
  const Scene s = sceneRoom(2);
  RenderOptions o;
  o.samples = 1;
  double worst = 0;
  int n = 0;
  for (Lens l : {Lens::pinhole, Lens::radtan, Lens::fisheye}) {
    Camera c;
    c.lens = l;
    c.fx = c.fy = 120;
    c.cx = 79.5;
    c.cy = 59.5;
    if (l == Lens::radtan) c.k = {-0.2, 0.05, 0.001, -0.002, 0};
    if (l == Lens::fisheye) c.k = {-0.02, 0.004, 0, 0, 0};
    const Pose p = lookAt(vec3(0.4, -0.6, 0.2), vec3(0, 0.3, 4));
    const Rendered r = render(s, c, p, 160, 120, o);
    for (int y = 0; y < 120; y += 3)
      for (int x = 0; x < 160; x += 3) {
        Vec3 d;
        if (r.depth.at(x, y) <= 0 || !c.ray(vec2(x, y), d)) continue;
        const Vec3 X = p.inverse() * (d * (double(r.depth.at(x, y)) / d[2]));
        worst = std::max(worst, (c.project(p * X) - vec2(x, y)).norm());
        // the point must lie on the primitive that was hit
        const int id = r.id.at(x, y);
        if (id < int(s.quads.size())) {
          const Quad &q = s.quads[size_t(id)];
          CHECK_LT(std::abs((X - q.o).dot(normalized(cross(q.ex, q.ey)))), 1e-5);
        } else {
          const Sphere &q = s.spheres[size_t(id) - s.quads.size()];
          CHECK_LT(std::abs((X - q.c).norm() - q.r), 1e-5);
        }
        ++n;
      }
  }
  NOTE("%d pixels, largest reprojection %.1e px", n, worst);
  CHECK(n > 5000);
  CHECK_LT(worst, 1e-4);
}
TEST(render_camera_is_upright) {
  // y points down: a point above the target lands in the upper half, one to the right (x) in the right half
  Camera c;
  const Pose p = lookAt(vec3(0, 0, 0), vec3(0, 0, 4));
  CHECK_LT(c.project(p * vec3(0, -1, 4))[1], c.cy);
  CHECK_LT(c.cx, c.project(p * vec3(1, 0, 4))[0]);
  CHECK_LT((p.R - Mat3::identity()).norm(), 1e-12);
}
TEST(render_noise_blur_and_determinism) {
  const Scene s = scenePlane(3);
  Camera c;
  const Pose p = lookAt(vec3(0, 0, -4), vec3(0, 0, 0));
  RenderOptions o;
  o.samples = 2;
  const Rendered clean = render(s, c, p, 160, 120, o);
  o.noise = 0.02;
  o.seed = 9;
  const Rendered a = render(s, c, p, 160, 120, o);
  threadLimit() = 1;
  CHECK(render(s, c, p, 160, 120, o).rgb.d == a.rgb.d);
  threadLimit() = 4;
  double v = 0, m = 0;
  size_t n = 0;
  for (size_t i = 0; i < a.rgb.d.size(); ++i) {
    if (clean.rgb.d[i] < 0.1f || clean.rgb.d[i] > 0.9f) continue;  // away from clipping
    const double e = double(a.rgb.d[i] - clean.rgb.d[i]);
    v += e * e;
    m += e;
    ++n;
  }
  NOTE("noise asked for 0.02, measured %.4f over %zu samples", std::sqrt(v / double(n)), n);
  CHECK_NEAR(std::sqrt(v / double(n)), 0.02, 0.0005);
  CHECK_LT(std::abs(m / double(n)), 0.0005);
  // motion blur is the mean of the renders along the shutter
  o.noise = 0;
  std::vector<Rendered> one;
  for (int k = 0; k < 4; ++k) {
    const Pose q{p.R, p.t + vec3(0.03 * k, 0, 0)};
    o.shutter.push_back(q);
    RenderOptions single;
    single.samples = 2;
    one.push_back(render(s, c, q, 160, 120, single));
  }
  const Rendered blur = render(s, c, p, 160, 120, o);
  double worst = 0;
  for (size_t i = 0; i < blur.rgb.d.size(); ++i) {
    double mean = 0;
    for (auto &r : one) mean += double(r.rgb.d[i]) / 4;
    worst = std::max(worst, std::abs(mean - double(blur.rgb.d[i])));
  }
  CHECK_LT(worst, 1e-6);
}
