// Bundle adjustment, rotation averaging, pose graphs and incremental structure from motion.
#pragma once
#include "features/features.hpp"
#include "geom/geom.hpp"
#include "render/camera.hpp"
#include <map>

namespace plx {

enum class Loss { none, huber, cauchy, tukey };
// rho(s) for squared residual norm s, and its derivative (the IRLS weight).
double lossRho(Loss l, double c, double s);
double lossWeight(Loss l, double c, double s);

struct BaObs { int view, point; Vec2 px; };
struct BaProblem {
  std::vector<Camera> cams;   // shared intrinsics
  std::vector<int> camOf;     // per view
  std::vector<Pose> poses;
  Pts3 points;
  std::vector<BaObs> obs;
};
enum class Gauge { fixed, free };  // fixed: pose 0 held, and the largest component of the baseline to pose 1
struct BaOptions {
  Loss loss = Loss::none;
  double lossScale = 1;
  Gauge gauge = Gauge::fixed;
  unsigned intrinsicsMask = 0;  // bit k: optimise intrinsic parameter k of every camera
  int maxIterations = 60;
  double relTol = 1e-12;
  bool fixStructure = false;    // only poses move
};
struct BaReport {
  double initialCost = 0, finalCost = 0;  // sum of rho over observations
  int iterations = 0;
  bool converged = false;
  std::vector<double> history;
  int envelope = 0, dense = 0;  // stored entries of the reduced system, and of its full lower triangle
};
BaReport bundleAdjust(BaProblem &p, const BaOptions &o);
// Derivatives of one reprojection residual: left perturbation of R, then t; point; intrinsics.
Vec2 reprojection(const Camera &c, const Pose &p, const Vec3 &X, const Vec2 &px, Mat<2, 6> *jc, Mat<2, 3> *jx, Mat<2, 9> *ji);
// Covariance of poses (and of optimised intrinsics) for unit pixel noise in the fixed gauge; 6 per view in order.
MatX poseCovariance(const BaProblem &p, const BaOptions &o);
double baCost(const BaProblem &p, const BaOptions &o);

// --- rotation averaging: R_j = R_ij R_i ----------------------------------------------------------
struct RelRot { int i, j; Mat3 R; };
std::vector<Mat3> averageRotations(int n, const std::vector<RelRot> &edges, int iterations = 60);

// --- pose graph with loop edges: T_j = E T_i -----------------------------------------------------
struct PoseEdge { int i, j; Pose E; double weight; };
double optimisePoseGraph(std::vector<Pose> &poses, const std::vector<PoseEdge> &edges, int iterations = 50);

// --- incremental structure from motion -----------------------------------------------------------
struct SfmImage { std::vector<Keypoint> kp; std::vector<Desc> desc; Camera cam; };
struct PairMatches { int a, b; std::vector<Match> m; };
struct SfmOptions { double pixelThreshold = 2.5; int minMatches = 25; uint64_t seed = 1; };
struct SfmResult {
  bool ok = false;
  std::vector<char> registered;
  std::vector<Pose> poses;
  Pts3 points;
  struct Track { std::vector<std::pair<int, int>> obs; };  // (image, keypoint)
  std::vector<Track> tracks;                               // parallel to points
  double rms = 0;
  std::vector<std::string> log;
};
std::vector<PairMatches> matchAllPairs(const std::vector<SfmImage> &im, const SfmOptions &o);
SfmResult incrementalSfm(const std::vector<SfmImage> &im, const std::vector<PairMatches> &pairs, const SfmOptions &o);

}  // namespace plx
