#include "core/parallel.hpp"
#include "dense/dense.hpp"
#include "render/render.hpp"
#include "test.hpp"
#include <algorithm>
using namespace plx;

namespace {
struct Pair { Camera cam; Pose a, b; Rendered ra, rb; double base; };
Pair makePair(uint64_t seed, int w, int h, double noise) {
  Pair p;
  p.cam.fx = p.cam.fy = 0.9 * w;
  p.cam.cx = (w - 1) / 2.0;
  p.cam.cy = (h - 1) / 2.0;
  p.base = 0.35;
  p.a = {Mat3::identity(), vec3(0.1, 0.2, 0)};
  p.b = {Mat3::identity(), vec3(0.1 - p.base, 0.2, 0)};
  const Scene s = sceneRoom(seed);
  RenderOptions o;
  o.noise = noise;
  p.ra = render(s, p.cam, p.a, w, h, o);
  o.seed = 2;
  p.rb = render(s, p.cam, p.b, w, h, o);
  return p;
}
struct DispStats { double epe, bad1, bad2, density; };
DispStats stats(const Pair &p, const Img &d, int maxD) {
  double n = 0, m = 0, e = 0, b1 = 0, b2 = 0;
  for (int y = 0; y < d.h; ++y)
    for (int x = 0; x < d.w; ++x) {
      const double z = double(p.ra.depth.at(x, y));
      if (z <= 0) continue;
      const double t = p.cam.fx * p.base / z;
      const int xr = int(std::lround(x - t));
      if (xr < 0 || t >= maxD - 1) continue;
      if (std::abs(p.rb.depth.at(xr, y) - p.ra.depth.at(x, y)) > 0.02 * z) continue;  // occluded in the right view
      ++n;
      if (d.at(x, y) < 0) continue;
      ++m;
      const double er = std::abs(double(d.at(x, y)) - t);
      e += er;
      b1 += er > 1;
      b2 += er > 2;
    }
  return {e / m, b1 / m, b2 / m, m / n};
}
}  // namespace

TEST(rectification_aligns_rows) {
  Rng g(81);
  for (int it = 0; it < 200; ++it) {
    Camera ca, cb;
    ca.lens = cb.lens = Lens::radtan;
    ca.k = {-0.2, 0.05, 0.001, 0, 0};
    cb.k = {-0.15, 0.02, 0, 0.001, 0};
    const Pose pa{expSO3(randomVec(g, 0.1)), randomVec(g, 0.1)};
    const Pose pb{expSO3(randomVec(g, 0.1)), vec3(-0.5, 0, 0) + randomVec(g, 0.05)};
    const Rectified r = rectify(ca, pa, cb, pb);
    CHECK_LT((r.Ra * r.Ra.t() - Mat3::identity()).norm(), 1e-12);
    CHECK(det(r.Ra) > 0 && det(r.Rb) > 0);
    for (int k = 0; k < 10; ++k) {
      const Vec3 X = Vec3{{g.uniform(-1, 1), g.uniform(-1, 1), g.uniform(2, 6)}};
      const Vec3 a = r.Ra * (pa * X), b = r.Rb * (pb * X);
      const Vec2 u = r.cam.project(a), v = r.cam.project(b);
      CHECK_NEAR(u[1], v[1], 1e-9);
      CHECK_NEAR(u[0] - v[0], r.cam.fx * r.baseline / a[2], 1e-9);
      CHECK(u[0] > v[0]);
    }
  }
}
TEST(rectified_distorted_pair_gives_true_depth) {
  // two turned, distorted cameras: rectify from calibration, match, and compare with the depth traced from the
  // rectified left camera itself
  Camera c;
  c.lens = Lens::radtan;
  c.fx = c.fy = 290;
  c.cx = 159.5;
  c.cy = 119.5;
  c.k = {-0.15, 0.04, 0.001, -0.001, 0};
  const Scene s = sceneRoom(6);
  const Pose a{expSO3(vec3(0.02, 0.03, 0.01)), vec3(0.1, 0.2, 0)}, b{expSO3(vec3(-0.01, -0.04, 0.02)), vec3(-0.22, 0.22, 0.03)};
  RenderOptions o;
  o.noise = 0.005;
  const Img ia = toGray(render(s, c, a, 320, 240, o).rgb);
  o.seed = 2;
  const Img ib = toGray(render(s, c, b, 320, 240, o).rgb);
  const Rectified r = rectify(c, a, c, b);
  const Img l = warpRectified(ia, c, r.Ra, r.cam, 320, 240), q = warpRectified(ib, c, r.Rb, r.cam, 320, 240);
  const Img d = sgm(l, q, SgmOptions{}).disparity;
  RenderOptions exact;
  exact.samples = 1;
  const Rendered gt = render(s, r.cam, Pose{r.Ra, vec3(0, 0, 0)} * a, 320, 240, exact);
  std::vector<double> e;
  for (int y = 20; y < 220; ++y)
    for (int x = 70; x < 300; ++x)
      if (d.at(x, y) > 1 && gt.depth.at(x, y) > 0) e.push_back(std::abs(r.cam.fx * r.baseline / double(d.at(x, y)) / double(gt.depth.at(x, y)) - 1));
  std::sort(e.begin(), e.end());
  NOTE("%zu pixels, median relative depth error %.4f, 90th percentile %.4f", e.size(), e[e.size() / 2], e[e.size() * 9 / 10]);
  CHECK(e.size() > 35000);
  CHECK_LT(e[e.size() / 2], 0.01);
  CHECK_LT(e[e.size() * 9 / 10], 0.04);
}
TEST(sgm_accuracy_table) {
  const int w = 320, h = 240, D = 64;
  for (double noise : {0.0, 0.02}) {
    const Pair p = makePair(5, w, h, noise);
    const Img l = toGray(p.ra.rgb), r = toGray(p.rb.rgb);
    SgmOptions o;
    o.maxDisparity = D;
    o.p2 = 60;
    const auto a = stats(p, sgm(l, r, o).disparity, D);
    o.leftRight = false;
    const auto b = stats(p, sgm(l, r, o).disparity, D);
    o.aggregate = false;
    const auto c = stats(p, sgm(l, r, o).disparity, D);
    NOTE("noise %.2f  SGM + check: epe %.3f bad1 %.1f%% bad2 %.1f%% density %.0f%%   SGM: epe %.3f bad1 %.1f%%   census only: epe %.2f bad1 %.1f%%", noise, a.epe,
         100 * a.bad1, 100 * a.bad2, 100 * a.density, b.epe, 100 * b.bad1, c.epe, 100 * c.bad1);
    CHECK_LT(a.epe, 0.5);
    CHECK_LT(a.bad2, 0.04);
    CHECK(a.density > 0.8);
    CHECK_LT(b.bad1 * 2, c.bad1);
    if (noise == 0) {
      threadLimit() = 1;
      o = SgmOptions{};
      o.maxDisparity = D;
      const auto one = sgm(l, r, o);
      threadLimit() = 4;
      CHECK(one.disparity.d == sgm(l, r, o).disparity.d);
    }
  }
}
TEST(patchmatch_mvs_depth) {
  const int w = 160, h = 120;
  Camera c;
  c.fx = c.fy = 150;
  c.cx = 79.5;
  c.cy = 59.5;
  const Scene s = sceneRoom(9);
  RenderOptions ro;
  ro.noise = 0.005;
  auto view = [&](const Vec3 &eye, uint64_t seed, Img *depth) {
    const Pose p = lookAt(eye, vec3(0, 0.3, 4));
    ro.seed = seed;
    const Rendered r = render(s, c, p, w, h, ro);
    if (depth) *depth = r.depth;
    return MvsView{toGray(r.rgb), c, p};
  };
  Img gt;
  const MvsView ref = view(vec3(0, -0.2, 0), 1, &gt);
  const std::vector<MvsView> src{view(vec3(-0.35, -0.2, 0), 2, nullptr), view(vec3(0.35, -0.2, 0), 3, nullptr), view(vec3(0, -0.55, 0), 4, nullptr),
                                 view(vec3(0.05, 0.15, 0), 5, nullptr)};
  MvsOptions o;
  o.zMin = 1.5;
  o.zMax = 9;
  const auto r = patchMatch(ref, src, o);
  std::vector<double> rel;
  int good = 0, n = 0;
  for (int y = 6; y < h - 6; ++y)
    for (int x = 6; x < w - 6; ++x) {
      if (gt.at(x, y) <= 0) continue;
      ++n;
      if (r.depth.at(x, y) <= 0) continue;
      rel.push_back(std::abs(double(r.depth.at(x, y) / gt.at(x, y)) - 1));
      good += rel.back() < 0.02;
    }
  std::nth_element(rel.begin(), rel.begin() + long(rel.size() / 2), rel.end());
  NOTE("median relative depth error %.4f, within 2%%: %.1f%% of all pixels, density %.1f%%", rel[rel.size() / 2], 100.0 * good / n, 100.0 * double(rel.size()) / n);
  CHECK_LT(rel[rel.size() / 2], 0.006);
  CHECK(good > 0.8 * n);
  threadLimit() = 1;
  o.iterations = 1;
  const auto a = patchMatch(ref, src, o);
  threadLimit() = 4;
  CHECK(patchMatch(ref, src, o).depth.d == a.depth.d);
}
TEST(marching_cubes_is_closed_and_converges) {
  double lastA = 1, lastV = 1;
  for (int n : {16, 32, 64}) {
    const double vox = 2.4 / (n - 1);
    Tsdf t(n, n, n, vec3(-1.2, -1.2, -1.2), vox, 3 * vox);
    for (int z = 0; z < n; ++z)
      for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
          t.d[t.id(x, y, z)] = float(std::clamp((t.at(x, y, z).norm() - 1) / t.trunc, -1.0, 1.0));
          t.w[t.id(x, y, z)] = 1;
        }
    const Mesh m = t.mesh();
    int open, euler;
    meshTopology(m, open, euler);
    const double ea = std::abs(meshArea(m) / (4 * M_PI) - 1), ev = std::abs(meshVolume(m) / (4 * M_PI / 3) - 1);
    NOTE("n=%d: %zu triangles, area error %.5f, volume error %.5f, open edges %d, Euler %d", n, m.f.size(), ea, ev, open, euler);
    CHECK(open == 0);
    CHECK(euler == 2);
    CHECK(meshVolume(m) > 0);  // triangles face outward
    CHECK_LT(ea * 2, lastA);
    CHECK_LT(ev * 2, lastV);
    lastA = ea;
    lastV = ev;
  }
  // random fields reach every one of the 254 cube cases; the surface must still be closed inside the grid
  Rng g(82);
  for (int it = 0; it < 12; ++it) {
    const int n = 14;
    Tsdf t(n, n, n, vec3(0, 0, 0), 1, 1);
    for (int z = 0; z < n; ++z)
      for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
          const bool border = !x || !y || !z || x == n - 1 || y == n - 1 || z == n - 1;
          t.d[t.id(x, y, z)] = border ? 1.0f : float(g.uniform(-1, 1));
          t.w[t.id(x, y, z)] = 1;
        }
    int open, euler;
    const Mesh m = t.mesh();
    meshTopology(m, open, euler);
    // an edge can be shared by four triangles where two sheets touch, never by an odd number
    std::vector<std::pair<int, int>> e;
    for (auto &f : m.f)
      for (int k = 0; k < 3; ++k) e.push_back({f[size_t(k)], f[size_t((k + 1) % 3)]});
    std::sort(e.begin(), e.end());
    int unmatched = 0;
    for (auto &q : e) unmatched += !std::binary_search(e.begin(), e.end(), std::make_pair(q.second, q.first));
    CHECK(unmatched == 0);
  }
}
TEST(tsdf_fusion_of_rendered_depth) {
  Scene s;
  Texture tx;
  s.spheres.push_back({vec3(0, 0, 0), 0.8, tx});
  Camera c;
  c.fx = c.fy = 180;
  c.cx = 79.5;
  c.cy = 79.5;
  const int n = 64;
  const double vox = 2.2 / (n - 1);
  Tsdf t(n, n, n, vec3(-1.1, -1.1, -1.1), vox, 4 * vox);
  RenderOptions ro;
  ro.samples = 1;
  for (int i = 0; i < 14; ++i) {
    const double a = i * 2.4, y = -1 + 2 * (i + 0.5) / 14;
    const Vec3 eye = vec3(std::cos(a) * std::sqrt(1 - y * y), y, std::sin(a) * std::sqrt(1 - y * y)) * 3.0;
    const Pose p = lookAt(eye, vec3(0, 0, 0), std::abs(y) > 0.95 ? vec3(1, 0, 0) : vec3(0, -1, 0));
    t.integrate(render(s, c, p, 160, 160, ro).depth, c, p);
  }
  const Mesh m = t.mesh();
  double e = 0, worst = 0;
  for (auto &v : m.v) {
    e += std::pow(v.norm() - 0.8, 2);
    worst = std::max(worst, std::abs(v.norm() - 0.8));
  }
  NOTE("%zu vertices, rms distance to the true sphere %.4f (voxel %.4f), worst %.4f", m.v.size(), std::sqrt(e / double(m.v.size())), vox, worst);
  CHECK(m.f.size() > 3000);
  CHECK_LT(std::sqrt(e / double(m.v.size())), 0.4 * vox);
}
TEST(icp_point_to_plane) {
  Camera c;
  c.fx = c.fy = 150;
  c.cx = 79.5;
  c.cy = 59.5;
  RenderOptions ro;
  ro.samples = 1;
  const Pose p = lookAt(vec3(0, -0.4, 0.2), vec3(0, 0.3, 4));
  const Pts3 dst = backProject(render(sceneRoom(4), c, p, 160, 120, ro).depth, c, p, 2);
  const Pts3 nrm = estimateNormals(dst, 12);
  Rng g(83);
  double worstR = 0, worstT = 0, plain = 0;
  for (int it = 0; it < 6; ++it) {
    const Pose T{expSO3(randomVec(g, 0.04)), randomVec(g, 0.06)};
    Pts3 src;
    for (size_t i = 0; i < dst.size(); i += 2) src.push_back(T.inverse() * (dst[i] + randomVec(g, 0.002)));
    for (int k = 0; k < 150; ++k) src.push_back(Vec3{{g.uniform(-2, 2), g.uniform(-1, 1), g.uniform(2, 6)}});  // clutter
    IcpOptions o;
    o.maxDistance = 0.4;
    const auto r = icpPointToPlane(src, dst, nrm, Pose{}, o);
    worstR = std::max(worstR, rotationAngle(r.pose.R, T.R));
    worstT = std::max(worstT, (r.pose.t - T.t).norm());
    o.robust = false;
    plain = std::max(plain, (icpPointToPlane(src, dst, nrm, Pose{}, o).pose.t - T.t).norm());
  }
  NOTE("largest rotation error %.5f rad, translation %.4f (without robust weights %.4f)", worstR, worstT, plain);
  CHECK_LT(worstR, 0.003);
  CHECK_LT(worstT, 0.008);
}
