// Planar-interleaved images, codecs, filters, warps and binary-image operations.
#pragma once
#include "core/linalg.hpp"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace plx {

template <class T> struct Image {
  int w = 0, h = 0, ch = 1;
  std::vector<T> d;
  Image() = default;
  Image(int width, int height, int channels = 1, T v = T{})
      : w(width), h(height), ch(channels), d(size_t(width) * size_t(height) * size_t(channels), v) {}
  T &at(int x, int y, int c = 0) { return d[(size_t(y) * size_t(w) + size_t(x)) * size_t(ch) + size_t(c)]; }
  T at(int x, int y, int c = 0) const { return d[(size_t(y) * size_t(w) + size_t(x)) * size_t(ch) + size_t(c)]; }
  T clamped(int x, int y, int c = 0) const {
    return at(x < 0 ? 0 : x >= w ? w - 1 : x, y < 0 ? 0 : y >= h ? h - 1 : y, c);
  }
  bool inside(int x, int y) const { return x >= 0 && y >= 0 && x < w && y < h; }
};
using Img = Image<float>;     // linear values in [0,1]
using Img8 = Image<uint8_t>;
using ImgI = Image<int>;

// --- codecs ---------------------------------------------------------------------------------
struct CodecError : std::runtime_error { using std::runtime_error::runtime_error; };
std::vector<uint8_t> inflateRaw(const uint8_t *p, size_t n, size_t maxOut);
std::vector<uint8_t> deflateRaw(const std::vector<uint8_t> &in);
std::vector<uint8_t> zlibDecompress(const std::vector<uint8_t> &in, size_t maxOut);
std::vector<uint8_t> zlibCompress(const std::vector<uint8_t> &in);
uint32_t crc32(const uint8_t *p, size_t n);
Img8 decodePng(const std::vector<uint8_t> &file);   // all colour types, depths 1-16, Adam7; gives 1, 3 or 4 channels
std::vector<uint8_t> encodePng(const Img8 &im);     // 1, 3 or 4 channels
Img8 decodePnm(const std::vector<uint8_t> &file);   // P2 P3 P5 P6
std::vector<uint8_t> encodePnm(const Img8 &im);
std::vector<uint8_t> readFile(const std::string &path);
void writeFile(const std::string &path, const std::vector<uint8_t> &data);
Img8 loadImage(const std::string &path);
void saveImage(const std::string &path, const Img8 &im);

// --- conversion -----------------------------------------------------------------------------
Img toFloat(const Img8 &im);
Img8 toByte(const Img &im);
Img toGray(const Img &im);
Vec3 rgbToLab(double r, double g, double b);
Vec3 rgbToHsv(double r, double g, double b);
Vec3 hsvToRgb(double h, double s, double v);

// --- filters --------------------------------------------------------------------------------
std::vector<float> gaussianKernel(double sigma);
Img convolveSeparable(const Img &im, const std::vector<float> &kx, const std::vector<float> &ky);
Img gaussian(const Img &im, double sigma);
Img gaussianRecursive(const Img &im, double sigma);  // Young - van Vliet with Triggs - Sdika boundaries
void gradient(const Img &im, Img &gx, Img &gy);      // central differences
void scharr(const Img &im, Img &gx, Img &gy);
Img halve(const Img &im);                            // binomial then decimate
std::vector<Img> pyramid(const Img &im, int levels);
Img medianFilter(const Img &im, int radius);

float bilinear(const Img &im, double x, double y, int c = 0);
float bicubic(const Img &im, double x, double y, int c = 0);
// dst(x) = src(H x); the footprint of each pixel is prefiltered through the pyramid (trilinear).
Img warpHomography(const Img &im, const Mat3 &H, int w, int h, float fill = 0);
Img resize(const Img &im, int w, int h);

struct Integral {
  int w = 0, h = 0;
  std::vector<double> s;
  explicit Integral(const Img &im);
  double sum(int x0, int y0, int x1, int y1) const;  // half open
};

// --- binary images --------------------------------------------------------------------------
Img8 erode(const Img8 &m, int radius);   // square element, van Herk running minimum
Img8 dilate(const Img8 &m, int radius);
Img distanceTransform(const Img8 &mask);  // exact Euclidean distance to the nearest zero pixel
struct Component { int label, area, x0, y0, x1, y1; double cx, cy; };
ImgI connectedComponents(const Img8 &m, std::vector<Component> &out, bool eight = true);
Img8 threshold(const Img &im, double t);
double otsu(const Img &im);
Img8 adaptiveThreshold(const Img &im, int radius, double bias);

// --- structure ------------------------------------------------------------------------------
Img8 canny(const Img &im, double sigma, double lo, double hi);
struct HoughLine { double rho, theta; int votes; };
std::vector<HoughLine> houghLines(const Img8 &edges, int minVotes, int maxLines);
struct MserRegion { int area, level; double cx, cy, variation; Mat<2, 2> cov; };
std::vector<MserRegion> mser(const Img8 &gray, int delta, int minArea, int maxArea, double maxVariation);

}  // namespace plx
