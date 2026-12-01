// Camera calibration, checkerboards, fiducial markers and hand-eye calibration.
#pragma once
#include "geom/geom.hpp"
#include "image/image.hpp"
#include "render/camera.hpp"

namespace plx {

struct CalibView { Pts3 X; Pts2 x; };  // planar target points (z = 0) and their pixels
struct Calibration {
  bool ok = false;
  Camera cam;
  std::vector<Pose> poses;
  double rms = 0;        // pixels, per point
  double sigma = 0;      // estimated noise per coordinate (degrees of freedom removed)
  MatX covariance;       // of the estimated intrinsics, in paramCount() order
};
// aspectFixed ties fy to fx. Lens decides which distortion terms are estimated.
Calibration calibrate(const std::vector<CalibView> &views, Lens lens, int width, int height);
std::optional<Pose> planarPose(const Pts3 &X, const Pts2 &normalised);

// --- checkerboard ---------------------------------------------------------------------------
Img drawCheckerboard(int innerCols, int innerRows, int cell, int margin);
// Inner corners row by row in the board's own frame; empty when the full grid is not seen.
Pts2 findCheckerboard(const Img &gray, int innerCols, int innerRows);

// --- markers --------------------------------------------------------------------------------
// 64 codes of 36 bits, pairwise Hamming distance >= 11 over all rotations: five flipped bits are corrected.
constexpr int kMarkerCount = 64, kMarkerBits = 6, kMarkerDistance = 11;
const std::vector<uint64_t> &markerCodes();
uint64_t rotateCode(uint64_t code);  // quarter turn clockwise
struct MarkerId { int id = -1, rotation = 0, errors = 0; };
MarkerId decodeMarker(uint64_t bits, int maxErrors = (kMarkerDistance - 1) / 2);
Img drawMarker(int id, int cell, int quiet = 2);  // black frame one cell wide, white quiet zone
struct MarkerHit { MarkerId code; Vec2 corner[4]; };  // corners clockwise from the marker's own top left
std::vector<MarkerHit> findMarkers(const Img &gray);

// --- hand-eye: A_i X = X B_i with A_i, B_i relative motions -----------------------------------
std::optional<Pose> handEye(const std::vector<Pose> &A, const std::vector<Pose> &B);

}  // namespace plx
