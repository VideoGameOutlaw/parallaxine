#include "args.hpp"
#include "calib/calib.hpp"
#include "dense/dense.hpp"
#include "render/render.hpp"
#include <algorithm>
#include <cstdio>
#include <filesystem>

namespace cli {
namespace {
void sizeOf(const Args &a, int &w, int &h, const char *d) {
  const std::string s = a.str("size", d);
  int n = 0;
  if (std::sscanf(s.c_str(), "%dx%d%n", &w, &h, &n) != 2 || size_t(n) != s.size() || w < 16 || h < 16 || w > 2048 || h > 2048)
    throw UsageError("--size must look like 320x240, each side 16 to 2048");
}
Scene sceneOf(const std::string &name, uint64_t seed) {
  if (name == "room") return sceneRoom(seed);
  if (name == "plane") return scenePlane(seed);
  if (name == "sphere") {
    Scene s;
    Texture t;
    t.seed = seed;
    t.scale = 3;
    s.spheres.push_back({vec3(0, 0, 0), 1, t});
    return s;
  }
  throw UsageError("--scene must be room, plane or sphere");
}
std::vector<PlyPoint> cloud(const Rendered &r, const Camera &c, const Pose &p, int step) {
  std::vector<PlyPoint> out;
  for (int y = 0; y < r.depth.h; y += step)
    for (int x = 0; x < r.depth.w; x += step) {
      Vec3 d;
      if (r.depth.at(x, y) <= 0 || !c.ray(vec2(x, y), d)) continue;
      const Vec3 X = p.inverse() * (d * (double(r.depth.at(x, y)) / d[2]));
      out.push_back({X, uint8_t(r.rgb.at(x, y, 0) * 255), uint8_t(r.rgb.at(x, y, 1) * 255), uint8_t(r.rgb.at(x, y, 2) * 255)});
    }
  return out;
}
int renderSet(const Args &a) {
  const std::string kind = a.need("set"), dir = a.need("out");
  const uint64_t seed = uint64_t(a.integer("seed", 1, 0, 1 << 30));
  const double noise = a.num("noise", 0.008, 0, 1);
  int w, h;
  sizeOf(a, w, h, kind == "boards" ? "640x480" : "320x240");
  Camera cam = cameraFrom(a, w, h);
  a.finish();
  Scene sc = sceneRoom(seed);
  std::vector<Pose> poses;
  std::string extra;
  if (kind == "stereo") {
    poses = {{Mat3::identity(), vec3(0.1, 0.2, 0)}, {Mat3::identity(), vec3(-0.25, 0.2, 0)}};
    extra = ",\"baseline\":0.35";
  } else if (kind == "sfm") {
    for (int i = 0; i < 8; ++i) {
      const double t = -0.42 + 0.12 * i;
      poses.push_back(lookAt(vec3(4.2 * std::sin(t), -0.25 + 0.05 * (i % 3), 4.0 - 4.2 * std::cos(t)), vec3(0, 0.3, 4.0)));
    }
  } else if (kind == "pano") {
    for (int i = 0; i < 5; ++i) {
      const Mat3 R = expSO3(vec3(0.03 * (i % 2), 0, 0.02 * i)) * expSO3(vec3(0, -0.22 * (i - 2), 0));
      poses.push_back({R, R * vec3(0, 0.2, 0)});
    }
  } else if (kind == "flow") {
    const Pose p = lookAt(vec3(0, -0.2, 0), vec3(0, 0.2, 4));
    poses = {p, {expSO3(vec3(0.008, 0.012, 0.02)) * p.R, p.t + vec3(0.08, 0, -0.1)}};
  } else if (kind == "boards") {
    const Img board = drawCheckerboard(8, 5, 24, 24);
    const double W = 0.6;
    sc = sceneTarget(board, W);
    const Vec3 mid = vec3(W / 2, W * board.h / board.w / 2, 0);
    Rng g(seed + 3);
    while (poses.size() < 12) {
      Pose p;
      p.R = expSO3(Vec3{{g.uniform(-0.55, 0.55), g.uniform(-0.55, 0.55), g.uniform(-0.6, 0.6)}});
      p.t = Vec3{{g.uniform(-0.08, 0.08), g.uniform(-0.08, 0.08), (cam.lens == Lens::fisheye ? 0.5 : 1.0) * g.uniform(0.8, 1.3)}} - p.R * mid;
      bool vis = true;
      for (double sx : {0.0, 1.0})
        for (double sy : {0.0, 1.0}) {
          const Vec2 u = cam.project(p * vec3(sx * 2 * mid[0], sy * 2 * mid[1], 0));
          vis = vis && u[0] > 4 && u[1] > 4 && u[0] < w - 5 && u[1] < h - 5;
        }
      if (vis) poses.push_back(p);
    }
    extra = ",\"cell\":" + json(W * 24 / board.w);
  } else {
    throw UsageError("--set must be stereo, sfm, pano, flow or boards");
  }
  std::filesystem::create_directories(dir);
  std::string truth = "{\"set\":" + json(kind) + ",\"camera\":" + jsonCamera(cam) + extra + ",\"views\":[";
  for (size_t i = 0; i < poses.size(); ++i) {
    RenderOptions o;
    o.noise = noise;
    o.seed = seed * 100 + i;
    char name[32];
    std::snprintf(name, sizeof name, "view%02zu.png", i);
    saveImage(dir + "/" + name, toByte(render(sc, cam, poses[i], w, h, o).rgb));
    truth += (i ? "," : "") + std::string("{\"image\":") + json(std::string(name)) + ",\"pose\":" + jsonPose(poses[i]) + "}";
  }
  writeText(dir + "/truth.json", truth + "]}\n");
  std::printf("%zu views in %s\n", poses.size(), dir.c_str());
  return 0;
}
}  // namespace

int cmdRender(const Args &a) {
  if (a.has("set")) return renderSet(a);
  int w, h;
  sizeOf(a, w, h, "320x240");
  const Camera cam = cameraFrom(a, w, h);
  const std::string name = a.str("scene", "room");
  const Scene sc = sceneOf(name, uint64_t(a.integer("seed", 1, 0, 1 << 30)));
  const Vec3 eye = a.vec("eye", name == "room" ? vec3(0, -0.2, 0) : vec3(0, 0, -4)), target = a.vec("target", name == "room" ? vec3(0, 0.2, 4) : vec3(0, 0, 0));
  if ((target - eye).norm() < 1e-9 || cross(target - eye, vec3(0, -1, 0)).norm() < 1e-9) throw UsageError("--eye and --target must differ and not be vertical");
  const Pose p = lookAt(eye, target);
  RenderOptions o;
  o.samples = a.integer("samples", 3, 1, 8);
  o.noise = a.num("noise", 0, 0, 1);
  o.seed = uint64_t(a.integer("seed", 1, 0, 1 << 30));
  const Vec3 blur = a.vec("blur", vec3(0, 0, 0));
  for (int k = 0; k < 7 && blur.norm() > 0; ++k) o.shutter.push_back({p.R, p.t + blur * ((k - 3) / 6.0)});
  const std::string out = a.need("out"), depth = a.str("depth", ""), ply = a.str("ply", ""), js = a.str("json", "");
  a.finish();
  const Rendered r = render(sc, cam, p, w, h, o);
  saveImage(out, toByte(r.rgb));
  if (!depth.empty()) {  // depth scaled so that the farthest pixel is 255
    float m = 1e-9f;
    for (float v : r.depth.d) m = std::max(m, v);
    Img d = r.depth;
    for (float &v : d.d) v /= m;
    saveImage(depth, toByte(d));
  }
  if (!ply.empty()) writePly(ply, cloud(r, cam, p, 2));
  if (!js.empty()) {
    std::string s = "{\"camera\":" + jsonCamera(cam) + ",\"pose\":" + jsonPose(p) + ",\"width\":" + std::to_string(w) + ",\"height\":" + std::to_string(h) + ",\"depth\":[";
    for (int y = 0; y < h; y += 8)
      for (int x = 0; x < w; x += 8) s += (x || y ? "," : "") + ("[" + std::to_string(x) + "," + std::to_string(y) + "," + json(double(r.depth.at(x, y))) + "]");
    writeText(js, s + "]}\n");
  }
  return 0;
}

int cmdBoard(const Args &a) {
  const Img b = drawCheckerboard(a.integer("cols", 8, 2, 40), a.integer("rows", 5, 2, 40), a.integer("pixels", 40, 4, 200), a.integer("margin", 40, 0, 400));
  const std::string out = a.need("out");
  a.finish();
  saveImage(out, toByte(b));
  return 0;
}
}  // namespace cli
