#include "render/render.hpp"
#include "core/parallel.hpp"
#include <algorithm>

namespace plx {

namespace {
double lattice(int64_t x, int64_t y, int64_t z, uint64_t seed) {
  uint64_t h = seed * 0x9E3779B97F4A7C15ull ^ uint64_t(x) * 0xD6E8FEB86659FD93ull ^ uint64_t(y) * 0xA0761D6478BD642Full ^
               uint64_t(z) * 0xE7037ED1A0B428DBull;
  h = (h ^ (h >> 32)) * 0xD6E8FEB86659FD93ull;
  h = (h ^ (h >> 29)) * 0xBF58476D1CE4E5B9ull;
  return double((h ^ (h >> 32)) >> 11) * 0x1.0p-53;
}
}  // namespace

double valueNoise(double x, double y, double z, uint64_t seed) {
  const double fx = std::floor(x), fy = std::floor(y), fz = std::floor(z);
  auto fade = [](double t) { return t * t * t * (t * (t * 6 - 15) + 10); };
  const double a = fade(x - fx), b = fade(y - fy), c = fade(z - fz);
  double s = 0;
  for (int k = 0; k < 8; ++k)
    s += ((k & 1) ? a : 1 - a) * ((k & 2) ? b : 1 - b) * ((k & 4) ? c : 1 - c) *
         lattice(int64_t(fx) + (k & 1), int64_t(fy) + ((k >> 1) & 1), int64_t(fz) + (k >> 2), seed);
  return s;
}

Vec3 Texture::sample(double u, double v, double w, double s01, double t01) const {
  if (kind == flat) return a;
  if (kind == checker) {
    const int64_t k = int64_t(std::floor(u * scale)) + int64_t(std::floor(v * scale)) + int64_t(std::floor(w * scale));
    return (k & 1) ? a : b;
  }
  if (kind == picture) {
    const double x = s01 * image.w - 0.5, y = t01 * image.h - 0.5;
    Vec3 c;
    for (int i = 0; i < 3; ++i) c[i] = double(bilinear(image, x, y, image.ch == 1 ? 0 : i));
    return c;
  }
  double n = 0, amp = 0.5, f = scale;  // four octaves, then a contrast curve so corners are distinct
  for (int o = 0; o < 4; ++o, amp *= 0.6, f *= 2.1) n += amp * (valueNoise(u * f, v * f, w * f, seed + uint64_t(o)) - 0.5);
  const double t = 0.5 + 0.5 * std::tanh(4.5 * n);
  const double hue = valueNoise(u * scale * 0.7, v * scale * 0.7, w * scale * 0.7, seed + 77) - 0.5;
  Vec3 c = a + (b - a) * t;
  c[0] *= 1 + 0.35 * hue;
  c[2] *= 1 - 0.35 * hue;
  return c;
}

void Scene::addBox(const Vec3 &lo, const Vec3 &hi, const Texture &t) {
  const Vec3 d = hi - lo, x = vec3(d[0], 0, 0), y = vec3(0, d[1], 0), z = vec3(0, 0, d[2]);
  quads.push_back({lo, x, y, t});
  quads.push_back({lo, y, z, t});
  quads.push_back({lo, z, x, t});
  quads.push_back({hi, -x, -y, t});
  quads.push_back({hi, -y, -z, t});
  quads.push_back({hi, -z, -x, t});
}

Hit trace(const Scene &sc, const Vec3 &o, const Vec3 &d, bool shade) {
  Hit h;
  double best = 1e30, bs = 0, bt = 0;
  for (size_t i = 0; i < sc.quads.size(); ++i) {
    const Quad &q = sc.quads[i];
    const Vec3 n = cross(q.ex, q.ey);
    const double dn = d.dot(n);
    if (dn == 0) continue;
    const double s = (q.o - o).dot(n) / dn;
    if (s <= 1e-9 || s >= best) continue;
    const Vec3 p = o + d * s, r = p - q.o;
    const double nn = n.dot(n), u = cross(r, q.ey).dot(n) / nn, v = cross(q.ex, r).dot(n) / nn;
    if (u < 0 || u > 1 || v < 0 || v > 1) continue;
    best = s;
    h.id = int(i);
    h.p = p;
    h.n = n / std::sqrt(nn) * (dn > 0 ? -1.0 : 1.0);
    bs = u;
    bt = v;
  }
  for (size_t i = 0; i < sc.spheres.size(); ++i) {
    const Sphere &q = sc.spheres[i];
    const Vec3 r = o - q.c;
    const double a = d.dot(d), b = r.dot(d), c = r.dot(r) - q.r * q.r, disc = b * b - a * c;
    if (disc < 0) continue;
    double s = (-b - std::sqrt(disc)) / a;
    if (s <= 1e-9) s = (-b + std::sqrt(disc)) / a;
    if (s <= 1e-9 || s >= best) continue;
    best = s;
    h.id = int(sc.quads.size() + i);
    h.p = o + d * s;
    h.n = (h.p - q.c) / q.r;
  }
  if (h.id < 0) {
    h.colour = sc.sky;
    return h;
  }
  h.s = best;
  if (!shade) return h;
  const double lam = std::max(0.0, h.n.dot(normalized(sc.light))), g = sc.ambient + (1 - sc.ambient) * lam;
  Vec3 c;
  if (h.id < int(sc.quads.size())) {
    const Quad &q = sc.quads[size_t(h.id)];
    c = q.tex.sample(bs * q.ex.norm(), bt * q.ey.norm(), 0, bs, bt);
  } else {
    const Sphere &q = sc.spheres[size_t(h.id) - sc.quads.size()];
    c = q.tex.sample(h.n[0] * q.r, h.n[1] * q.r, h.n[2] * q.r, 0, 0);
  }
  h.colour = c * g;
  return h;
}

Rendered render(const Scene &sc, const Camera &cam, const Pose &pose, int w, int h, const RenderOptions &opt) {
  Rendered out{Img(w, h, 3), Img(w, h), ImgI(w, h, 1, -1)};
  std::vector<Pose> poses = opt.shutter;
  if (poses.empty()) poses.push_back(pose);
  const int n = std::max(1, opt.samples);
  parallelFor(h, [&](int y) {
    Rng g(opt.seed * 1000003 + uint64_t(y));
    for (int x = 0; x < w; ++x) {
      Vec3 acc, dir;
      for (const Pose &p : poses) {
        const Mat3 rt = p.R.t();
        const Vec3 c = p.centre();
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < n; ++i) {
            if (!cam.ray(vec2(x + (i + 0.5) / n - 0.5, y + (j + 0.5) / n - 0.5), dir)) continue;
            acc += trace(sc, c, rt * dir).colour;
          }
      }
      acc = acc / double(n * n * int(poses.size()));
      for (int k = 0; k < 3; ++k)
        out.rgb.at(x, y, k) = float(std::clamp(acc[k] + (opt.noise > 0 ? opt.noise * g.normal() : 0.0), 0.0, 1.0));
      if (cam.ray(vec2(x, y), dir)) {
        const Hit t = trace(sc, pose.centre(), pose.R.t() * dir, false);
        out.id.at(x, y) = t.id;
        out.depth.at(x, y) = t.id < 0 ? 0.0f : float(t.s * dir[2]);
      }
    }
  });
  return out;
}

Scene sceneRoom(uint64_t seed) {
  Scene s;
  auto tex = [&](int k, Vec3 a, Vec3 b, double scale) {
    Texture t;
    t.a = a;
    t.b = b;
    t.scale = scale;
    t.seed = seed * 131 + uint64_t(k) * 17;
    return t;
  };
  s.quads.push_back({vec3(-6, 1.2, -2), vec3(12, 0, 0), vec3(0, 0, 11), tex(1, vec3(0.1, 0.12, 0.1), vec3(0.85, 0.82, 0.7), 2.2)});
  s.quads.push_back({vec3(-6, -4.8, 6.5), vec3(12, 0, 0), vec3(0, 6, 0), tex(2, vec3(0.12, 0.1, 0.16), vec3(0.9, 0.9, 0.85), 1.6)});
  s.addBox(vec3(-1.9, -0.1, 3.2), vec3(-0.7, 1.2, 4.4), tex(3, vec3(0.2, 0.08, 0.06), vec3(0.95, 0.75, 0.6), 2.6));
  s.addBox(vec3(0.5, 0.3, 2.6), vec3(1.4, 1.2, 3.4), tex(4, vec3(0.05, 0.1, 0.2), vec3(0.7, 0.85, 0.95), 3.2));
  s.addBox(vec3(-0.3, -0.9, 4.9), vec3(1.9, 1.2, 5.6), tex(5, vec3(0.06, 0.14, 0.08), vec3(0.8, 0.95, 0.75), 2.2));
  s.spheres.push_back({vec3(-0.25, 0.65, 3.0), 0.55, tex(6, vec3(0.18, 0.1, 0.02), vec3(1.0, 0.9, 0.6), 2.8)});
  return s;
}
Scene scenePlane(uint64_t seed) {
  Scene s;
  Texture t;
  t.seed = seed;
  t.scale = 1.5;
  s.quads.push_back({vec3(-20, -20, 0), vec3(40, 0, 0), vec3(0, 40, 0), t});
  return s;
}
Scene sceneTarget(const Img &picture, double width) {
  Scene s;
  Texture t;
  t.kind = Texture::picture;
  t.image = picture;
  s.ambient = 1;
  s.quads.push_back({vec3(0, 0, 0), vec3(width, 0, 0), vec3(0, width * picture.h / picture.w, 0), t});
  return s;
}

}  // namespace plx
