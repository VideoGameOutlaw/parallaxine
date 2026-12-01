// Corners, scale-invariant and binary features, and matching.
#pragma once
#include "core/rng.hpp"
#include "image/image.hpp"
#include <array>

namespace plx {

struct Corner { double x, y; float score; };
std::vector<Corner> harris(const Img &im, double sigma, double relThreshold, int nms, int maxCount);
std::vector<Corner> fast9(const Img &im, double threshold, int nms);
// Iterative gradient-orthogonality refinement (Foerstner); returns false when it leaves the window.
bool refineCorner(const Img &im, double &x, double &y, int radius);
bool refineCorner(const Img &gx, const Img &gy, double &x, double &y, int radius);

struct Keypoint { double x, y, scale, angle; float response; int octave; };
using Desc = std::array<float, 128>;
struct DogParams { int scales = 3; double sigma0 = 1.6, contrast = 0.012, edge = 10; int maxCount = 2000; bool upsample = true; };
void detectDog(const Img &gray, const DogParams &p, std::vector<Keypoint> &kp, std::vector<Desc> &desc);

using Bits = std::array<uint64_t, 4>;
void detectOrb(const Img &gray, int levels, int maxCount, std::vector<Keypoint> &kp, std::vector<Bits> &desc);
inline int hamming(const Bits &a, const Bits &b) {
  int n = 0;
  for (int i = 0; i < 4; ++i) n += __builtin_popcountll(a[size_t(i)] ^ b[size_t(i)]);
  return n;
}

// Randomised KD trees searched with one shared best-bin-first queue. maxChecks <= 0 gives the exact answer.
class KdForest {
 public:
  KdForest(const std::vector<float> &data, int dim, int trees, uint64_t seed);
  struct Hit { int id; float d2; };
  std::vector<Hit> knn(const float *q, int k, int maxChecks) const;

 private:
  struct Node { int dim, left, right, begin, end; float split; };
  struct Tree { std::vector<Node> nodes; std::vector<int> ids; };
  int build(Tree &t, int b, int e, Rng &g);
  const std::vector<float> &data_;
  int dim_, n_;
  std::vector<Tree> trees_;
};

// Multi-probe locality-sensitive hashing for 256-bit strings.
class Lsh {
 public:
  Lsh(const std::vector<Bits> &data, int tables, int keyBits, uint64_t seed);
  struct Hit { int id, d; };
  std::vector<Hit> knn(const Bits &q, int k, int probes) const;

 private:
  uint32_t key(const Bits &b, int table) const;
  const std::vector<Bits> &data_;
  int bits_;
  std::vector<std::vector<int>> pos_;
  std::vector<std::vector<std::pair<uint32_t, int>>> tab_;
};

struct Match { int a, b; float d, ratio; };  // ratio: best over second best (0 when there is no second)
std::vector<Match> matchDesc(const std::vector<Desc> &a, const std::vector<Desc> &b, double ratio, bool mutual, uint64_t seed, int checks = 160);
std::vector<Match> matchBits(const std::vector<Bits> &a, const std::vector<Bits> &b, double ratio, int maxDist, bool mutual, uint64_t seed);

}  // namespace plx
