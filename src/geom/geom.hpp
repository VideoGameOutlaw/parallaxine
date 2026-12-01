// Minimal and least-squares solvers of multi-view geometry.
#pragma once
#include "core/so3.hpp"
#include <algorithm>
#include <functional>
#include <optional>
#include <vector>

namespace plx {

using Pts2 = std::vector<Vec2>;
using Pts3 = std::vector<Vec3>;

// --- two views; convention: x2^T F x1 = 0, x2 ~ H x1, X2 = R X1 + t, E = [t]x R -----------------
std::optional<Mat3> homographyDlt(const Pts2 &a, const Pts2 &b);      // n >= 4, normalised
Mat3 refineHomography(const Mat3 &H, const Pts2 &a, const Pts2 &b);   // Gauss-Newton on the forward transfer error
std::optional<Mat3> fundamental8(const Pts2 &a, const Pts2 &b);       // n >= 8, normalised, rank two enforced
std::vector<Mat3> fundamental7(const Pts2 &a, const Pts2 &b);         // one to three solutions
std::vector<Mat3> essential5(const Pts2 &a, const Pts2 &b);           // normalised coordinates, up to ten solutions
double sampson2(const Mat3 &F, const Vec2 &a, const Vec2 &b);         // squared Sampson distance
double transfer2(const Mat3 &H, const Vec2 &a, const Vec2 &b);        // squared forward transfer error
Mat3 refineFundamental(const Mat3 &F, const Pts2 &a, const Pts2 &b);  // Gauss-Newton on Sampson, rank two kept
Pose refineEssential(const Pose &p, const Pts2 &a, const Pts2 &b);    // rotation and unit translation, Sampson error
std::vector<Pose> decomposeEssential(const Mat3 &E);                  // four candidates, |t| = 1
inline Mat3 essentialOf(const Pose &p) { return skew(p.t) * p.R; }
// Chooses the decomposition with most points in front of both cameras.
Pose recoverPose(const Mat3 &E, const Pts2 &a, const Pts2 &b, int *inFront = nullptr);

// --- triangulation ------------------------------------------------------------------------------
Vec3 triangulateLinear(const std::vector<Pose> &poses, const Pts2 &x);  // normalised coordinates
void optimalCorrection(const Mat3 &F, const Vec2 &a, const Vec2 &b, Vec2 &oa, Vec2 &ob);  // Hartley and Sturm
Vec3 triangulateRefine(const std::vector<Pose> &poses, const Pts2 &x, Vec3 X);

// --- absolute pose ------------------------------------------------------------------------------
std::vector<Pose> p3p(const Vec3 rays[3], const Vec3 X[3]);          // up to four solutions
std::vector<Pose> pnpAll(const Pts3 &X, const Pts2 &x);              // minima of the algebraic cost, best first (n >= 4)
Pose refinePose(const Pose &p, const Pts3 &X, const Pts2 &x);        // normalised reprojection error

// --- alignment ----------------------------------------------------------------------------------
struct Similarity { double s = 1; Mat3 R = Mat3::identity(); Vec3 t{}; Vec3 operator*(const Vec3 &x) const { return R * x * s + t; } };
std::optional<Similarity> alignPoints(const Pts3 &from, const Pts3 &to, bool withScale);  // Umeyama; nullopt when collinear
Mat3 wahba(const Pts3 &from, const Pts3 &to);                                             // rotation only, unit vectors

// --- robust estimation --------------------------------------------------------------------------
struct RansacOptions {
  double threshold = 1;       // same unit as sqrt(error)
  double confidence = 0.999;
  int maxIterations = 20000;
  uint64_t seed = 1;
  bool msac = true;           // truncated quadratic score instead of counting
  bool local = true;          // LO-RANSAC refinement of each new best
  std::vector<int> order;     // PROSAC: indices from best to worst quality
};
template <class M> struct RansacResult { M model{}; std::vector<char> inlier; int inliers = 0, iterations = 0; double score = 1e300; bool ok = false; };
// Draws needed so that an all-inlier sample of size m is seen with the given confidence (sampling without replacement).
double ransacTrials(int inliers, int n, int m, double confidence);
// One PROSAC/uniform sample without replacement.
class Sampler {
 public:
  Sampler(int n, int m, const RansacOptions &o);
  const std::vector<int> &draw();

 private:
  int n_, m_, pool_, t_ = 0;
  double tn_ = 1, tpool_ = 1;
  const RansacOptions &o_;
  Rng g_;
  std::vector<int> idx_;
};

template <class M> RansacResult<M> ransac(int n, int m, const std::function<std::vector<M>(const std::vector<int> &)> &solve,
                                          const std::function<double(const M &, int)> &error,
                                          const std::function<std::optional<M>(const M &, const std::vector<int> &)> &refit,
                                          const RansacOptions &o) {
  RansacResult<M> best;
  if (n < m) return best;
  const double t2 = o.threshold * o.threshold;
  auto score = [&](const M &md, int &count) {
    double s = 0;
    count = 0;
    for (int i = 0; i < n; ++i) {
      const double e = error(md, i);
      if (e < t2) {
        ++count;
        if (o.msac) s += e / t2;
      } else {
        s += 1;
      }
    }
    return s;
  };
  auto inliersOf = [&](const M &md, double f) {
    std::vector<int> v;
    for (int i = 0; i < n; ++i)
      if (error(md, i) < t2 * f) v.push_back(i);
    return v;
  };
  Sampler sampler(n, m, o);
  Rng lg(o.seed + 99);
  double need = o.maxIterations;
  int it = 0;
  for (; it < o.maxIterations && it < need; ++it) {
    for (const M &cand : solve(sampler.draw())) {
      int c = 0;
      const double s = score(cand, c);
      if (c < m || s >= best.score) continue;
      best.score = s;
      best.model = cand;
      best.inliers = c;
      best.ok = true;
      if (o.local && refit) {  // inner samples of the inliers, then refits with a shrinking threshold
        auto consider = [&](const M &md) {
          int cc = 0;
          const double ss = score(md, cc);
          if (ss < best.score && cc >= m) {
            best.score = ss;
            best.model = md;
            best.inliers = cc;
          }
        };
        const std::vector<int> base = inliersOf(cand, 1);
        for (int k = 0; k < 6; ++k) {
          std::vector<int> sub = base;
          const size_t want = std::min(sub.size(), size_t(std::max(2 * m, 14)));
          if (k && sub.size() > want) {
            for (size_t i = 0; i < want; ++i) std::swap(sub[i], sub[i + size_t(lg.below(int(sub.size() - i)))]);
            sub.resize(want);
          }
          auto r = refit(best.model, sub);
          for (double f : {4.0, 2.0, 1.0}) {
            if (!r) break;
            consider(*r);
            const auto in = inliersOf(*r, f);
            if (int(in.size()) < m + 1) break;
            r = refit(*r, in);
          }
          if (r) consider(*r);
          if (sub.size() == base.size() && k) break;
        }
      }
      need = ransacTrials(best.inliers, n, m, o.confidence);
    }
  }
  best.iterations = it;
  if (!best.ok) return best;
  if (refit)  // final polish on all inliers
    for (int k = 0; k < 4; ++k) {
      const auto r = refit(best.model, inliersOf(best.model, 1));
      int c = 0;
      if (!r) break;
      const double s = score(*r, c);
      if (s >= best.score) break;
      best.score = s;
      best.model = *r;
      best.inliers = c;
    }
  best.inlier.assign(size_t(n), 0);
  best.inliers = 0;
  for (int i = 0; i < n; ++i) {
    best.inlier[size_t(i)] = error(best.model, i) < t2;
    best.inliers += best.inlier[size_t(i)];
  }
  return best;
}

RansacResult<Mat3> ransacHomography(const Pts2 &a, const Pts2 &b, const RansacOptions &o);
RansacResult<Mat3> ransacFundamental(const Pts2 &a, const Pts2 &b, const RansacOptions &o);
RansacResult<Pose> ransacEssential(const Pts2 &a, const Pts2 &b, const RansacOptions &o);  // normalised coordinates
RansacResult<Pose> ransacPnp(const Pts3 &X, const Pts2 &x, const RansacOptions &o);        // normalised coordinates
RansacResult<Similarity> ransacSimilarity(const Pts3 &a, const Pts3 &b, bool withScale, const RansacOptions &o);

// Fundamental matrix with rank check. When one homography explains the inliers of F, plane-and-parallax
// completion looks for the two off-plane matches that F needs; without them only H is trustworthy.
struct DegenResult {
  enum Status { failed, general, planeParallax, planar } status = failed;
  Mat3 F, H;
  std::vector<char> inlier;
  int planeInliers = 0;
};
DegenResult fundamentalWithDegeneracy(const Pts2 &a, const Pts2 &b, const RansacOptions &o);

}  // namespace plx
