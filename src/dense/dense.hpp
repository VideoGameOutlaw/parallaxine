// Dense stereo, multi-view stereo, volumetric fusion and point-cloud registration.
#pragma once
#include "geom/geom.hpp"
#include "image/image.hpp"
#include "render/camera.hpp"

namespace plx {

// --- rectification --------------------------------------------------------------------------
struct Rectified {
  Camera cam;        // common pinhole camera of both rectified views
  Mat3 Ra, Rb;       // original camera frame -> rectified frame
  double baseline;   // > 0, second camera to the right of the first
};
Rectified rectify(const Camera &a, const Pose &pa, const Camera &b, const Pose &pb);
Img warpRectified(const Img &im, const Camera &orig, const Mat3 &R, const Camera &rect, int w, int h);

// --- stereo ---------------------------------------------------------------------------------
std::vector<uint64_t> censusTransform(const Img &gray, int rx = 4, int ry = 3);
struct SgmOptions { int maxDisparity = 64; int p1 = 7, p2 = 60; bool leftRight = true; double lrTolerance = 1; bool aggregate = true; double uniqueness = 0.97; };
struct SgmResult { Img disparity; std::vector<uint16_t> cost; int w, h, d; };  // disparity < 0 where rejected
SgmResult sgm(const Img &left, const Img &right, const SgmOptions &o);

// --- multi-view stereo ------------------------------------------------------------------------
struct MvsView { Img gray; Camera cam; Pose pose; };
struct MvsOptions { double zMin = 1, zMax = 10; int iterations = 4, radius = 4; uint64_t seed = 1; double maxCost = 0.45; };
struct MvsResult { Img depth; Image<float> normal; Img cost; };  // depth 0 where the cost is above maxCost
MvsResult patchMatch(const MvsView &ref, const std::vector<MvsView> &src, const MvsOptions &o);

// --- fusion ------------------------------------------------------------------------------------
struct Mesh {
  Pts3 v;
  std::vector<std::array<int, 3>> f;
};
struct Tsdf {
  int nx, ny, nz;
  Vec3 origin;
  double voxel, trunc;
  std::vector<float> d, w;
  Tsdf(int x, int y, int z, const Vec3 &o, double voxelSize, double truncation);
  size_t id(int x, int y, int z) const { return size_t(z) * size_t(nx) * size_t(ny) + size_t(y) * size_t(nx) + size_t(x); }
  Vec3 at(int x, int y, int z) const { return origin + vec3(x, y, z) * voxel; }
  void integrate(const Img &depth, const Camera &cam, const Pose &pose);
  Mesh mesh() const;  // marching cubes; cells touching unseen voxels are skipped
};
double meshArea(const Mesh &m);
double meshVolume(const Mesh &m);
// Number of edges not shared by exactly two triangles, and the Euler characteristic.
void meshTopology(const Mesh &m, int &openEdges, int &euler);

// --- registration -----------------------------------------------------------------------------
Pts3 estimateNormals(const Pts3 &p, int k);
struct IcpOptions { int iterations = 40; double maxDistance = 0.3; bool robust = true; };
struct IcpResult { Pose pose; double rms = 0; int pairs = 0, iterations = 0; };
IcpResult icpPointToPlane(const Pts3 &src, const Pts3 &dst, const Pts3 &dstNormals, const Pose &init, const IcpOptions &o);

Pts3 backProject(const Img &depth, const Camera &cam, const Pose &pose, int step);

}  // namespace plx
