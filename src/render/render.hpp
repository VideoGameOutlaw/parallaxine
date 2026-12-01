// A small ray caster: textured quads and spheres, any lens, area sampling, motion blur and noise.
// It returns exact depth and the exact world point behind every pixel centre.
#pragma once
#include "image/image.hpp"
#include "render/camera.hpp"
#include <functional>

namespace plx {

// Texture: colour from surface coordinates (world units on quads, unit vector components on spheres).
struct Texture {
  enum Kind { flat, checker, noise, picture } kind = noise;
  Vec3 a = vec3(0.15, 0.15, 0.15), b = vec3(0.9, 0.9, 0.9);
  double scale = 1;
  uint64_t seed = 1;
  Img image;  // picture: stretched over the quad
  Vec3 sample(double u, double v, double w, double s01, double t01) const;
};
struct Quad { Vec3 o, ex, ey; Texture tex; };  // o + s ex + t ey, s,t in [0,1]
struct Sphere { Vec3 c; double r; Texture tex; };
struct Scene {
  std::vector<Quad> quads;
  std::vector<Sphere> spheres;
  Vec3 sky = vec3(0.55, 0.6, 0.66);
  Vec3 light = vec3(0.3, -0.8, -0.5);
  double ambient = 0.75;
  void addBox(const Vec3 &lo, const Vec3 &hi, const Texture &t);
};
struct Hit { double s = -1; int id = -1; Vec3 p, n, colour; };
Hit trace(const Scene &sc, const Vec3 &o, const Vec3 &d, bool shade = true);

struct RenderOptions {
  int samples = 3;         // per axis
  double noise = 0;        // Gaussian sigma in [0,1] units
  uint64_t seed = 1;
  std::vector<Pose> shutter;  // extra poses averaged for motion blur
};
struct Rendered { Img rgb; Img depth; ImgI id; };  // depth is camera z at pixel centres, 0 where the ray escapes
Rendered render(const Scene &sc, const Camera &cam, const Pose &pose, int w, int h, const RenderOptions &opt = {});

// Scenes used by tests, the CLI and the benchmarks.
Scene sceneRoom(uint64_t seed);     // ground, back wall, boxes and a sphere
Scene scenePlane(uint64_t seed);    // one textured plane
Scene sceneTarget(const Img &picture, double width);  // picture on z = 0, x right, y down, origin at its corner

double valueNoise(double x, double y, double z, uint64_t seed);

}  // namespace plx
