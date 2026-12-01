// Graph cuts, segmentation, gradient-domain editing, seam carving and panoramas.
#pragma once
#include "core/so3.hpp"
#include "image/image.hpp"
#include "render/camera.hpp"
#include <functional>
#include <vector>

namespace plx {

// --- max-flow (Dinic with current arcs, arcs stored in pairs) -------------------------------------
class MaxFlow {
 public:
  explicit MaxFlow(int nodes) : head_(size_t(nodes), -1), level_(size_t(nodes), 0), cur_(size_t(nodes), 0) {}
  void arc(int a, int b, double cap, double rev = 0);
  double run(int s, int t);
  bool sourceSide(int v) const { return level_[size_t(v)] >= 0; }  // after run()
  double flowOn(int k) const { return flow_[size_t(k)]; }          // k-th arc() call
 private:
  struct Arc { int to, next; double cap; };
  bool bfs(int s, int t);
  std::vector<int> head_, level_, cur_;
  std::vector<Arc> a_;
  std::vector<double> orig_, flow_;
};
// Two-label cut on an image grid: unary costs per pixel for labels 0 and 1, pairwise cost between neighbours.
Img8 gridCut(int w, int h, const std::vector<double> &cost0, const std::vector<double> &cost1,
             const std::function<double(int, int)> &pairwise, double *energy = nullptr, bool eight = true);
// Alpha expansion for metric pairwise terms weight(p,q) * dist(lp, lq).
struct MrfResult { std::vector<int> label; double energy; int sweeps; };
MrfResult alphaExpansion(int w, int h, int labels, const std::vector<double> &unary,
                         const std::function<double(int, int)> &weight, const std::function<double(int, int)> &dist, int maxSweeps = 8);
double mrfEnergy(int w, int h, int labels, const std::vector<double> &unary, const std::function<double(int, int)> &weight,
                 const std::function<double(int, int)> &dist, const std::vector<int> &l);
// Interactive segmentation: marks holds 0 unknown, 1 background, 2 foreground strokes.
Img8 segmentStrokes(const Img &rgb, const Img8 &marks, double lambda = 8, int rounds = 3);

// --- clustering ---------------------------------------------------------------------------------------
Img meanShift(const Img &rgb, double spatial, double range, int iterations = 12);
ImgI slic(const Img &rgb, int regions, double compactness, int iterations = 10);  // connected labels from 0

// --- active contours ------------------------------------------------------------------------------------
std::vector<Vec2> snake(const Img &gray, std::vector<Vec2> pts, double alpha, double beta, double kappa, int iterations, double sigma = 1.5);

// --- gradient domain ---------------------------------------------------------------------------------------
Img poissonBlend(const Img &src, const Img &dst, const Img8 &mask, int ox, int oy, double *residual = nullptr);

// --- seam carving ----------------------------------------------------------------------------------------
std::vector<int> verticalSeam(const Img &energy);  // column per row
Img carve(const Img &rgb, int newWidth);

// --- panoramas ---------------------------------------------------------------------------------------------
struct PanoPair { int a, b; std::vector<Vec2> pa, pb; };
struct Pano { std::vector<Mat3> R; double focal = 0, rms = 0; std::vector<char> used; };  // camera ray = R world ray
Pano solvePanorama(int images, int w, int h, const std::vector<PanoPair> &pairs, double focalGuess);
std::vector<PanoPair> matchPanorama(const std::vector<Img> &gray, uint64_t seed);
Img renderPanorama(const std::vector<Img> &rgb, const Pano &p, int width, int bands);  // equirectangular crop

}  // namespace plx
