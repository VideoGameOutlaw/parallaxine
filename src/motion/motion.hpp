// Feature tracking, dense flow, direct odometry, background models and multi-object tracking.
#pragma once
#include "core/so3.hpp"
#include "image/image.hpp"
#include "render/camera.hpp"
#include <vector>

namespace plx {

// --- Lucas-Kanade -----------------------------------------------------------------------------
enum class LkModel { translation, affine };
struct LkOptions { int radius = 8, levels = 4, iterations = 30; LkModel model = LkModel::translation; double maxResidual = 0.12; };
struct LkTrack { double x, y; Mat<2, 2> A; double residual; bool ok; };
// Inverse compositional pyramidal tracking of points from a to b.
std::vector<LkTrack> trackLk(const Img &a, const Img &b, const std::vector<Vec2> &pts, const LkOptions &o);

// --- dense flow ---------------------------------------------------------------------------------
struct FlowOptions { double lambda = 60, theta = 0.25, tau = 0.12; int levels = 5, warps = 6, iterations = 60; };
Img tvl1Flow(const Img &a, const Img &b, const FlowOptions &o);  // two channels: a(x) ~ b(x + u)
double endpointError(const Img &flow, const Img &truth, const Img8 &mask, double *bad1 = nullptr);

// --- direct visual odometry ------------------------------------------------------------------------
struct VoOptions { int levels = 4, iterations = 40; double huber = 0.02; };
// Pose of b relative to a (x_b = T x_a) from photometric alignment with the depth of a.
Pose directOdometry(const Img &a, const Img &depthA, const Img &b, const Camera &cam, const Pose &init, const VoOptions &o);

// --- background subtraction: adaptive Gaussian mixture ------------------------------------------------
class BackgroundModel {
 public:
  BackgroundModel(int w, int h, double rate = 0.03, double k = 3.0);
  Img8 update(const Img &gray);  // 255 where the pixel does not fit the background

 private:
  struct G { float w, m, v; };
  int w_, h_, n_ = 0;
  double rate_, k_;
  std::vector<G> g_;
};

// --- tracking ------------------------------------------------------------------------------------------
// Minimum-cost assignment (rows <= columns or not); entries >= forbid are never chosen. Returns a column or -1 per row.
std::vector<int> hungarian(const MatX &cost, double forbid = 1e17);
struct Kalman {  // constant velocity, state x y vx vy
  Mat<4, 1> x;
  Mat<4, 4> P;
  void init(const Vec2 &z, double posVar, double velVar);
  void predict(double q);                  // q: acceleration variance
  double mahalanobis2(const Vec2 &z, double r) const;
  void update(const Vec2 &z, double r);    // Joseph form
};
struct Track { int id, age = 0, missed = 0, hits = 0; Kalman kf; };
class Tracker {
 public:
  double processVar = 0.5, measureVar = 1.5, gate = 13.8;  // chi-square 2 dof at 0.999
  int maxMissed = 8, confirm = 3;
  void step(const std::vector<Vec2> &detections);
  std::vector<Track> tracks;

 private:
  int next_ = 1;
};

}  // namespace plx
