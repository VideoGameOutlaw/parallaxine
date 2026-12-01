// Command-line parsing and small writers shared by the commands.
#pragma once
#include "core/linalg.hpp"
#include "image/image.hpp"
#include "render/camera.hpp"
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cli {
using namespace plx;

struct UsageError : std::runtime_error { using std::runtime_error::runtime_error; };

struct Args {
  std::vector<std::string> pos;
  std::map<std::string, std::string> opt;
  mutable std::map<std::string, bool> used;
  bool has(const std::string &k) const { used[k] = true; return opt.count(k) > 0; }
  std::string str(const std::string &k, const std::string &d) const { return has(k) ? opt.at(k) : d; }
  double num(const std::string &k, double d, double lo, double hi) const;
  int integer(const std::string &k, int d, int lo, int hi) const;
  std::vector<double> list(const std::string &k, size_t n, std::vector<double> d) const;  // n = 0: any length up to 8
  Vec3 vec(const std::string &k, const Vec3 &d) const;
  std::string need(const std::string &k) const;
  void finish() const;  // rejects unknown options
};
Args parse(int argc, char **argv, int from);
double parseNumber(const std::string &s, const std::string &what);

Camera cameraFrom(const Args &a, int w, int h);  // --f --fx --fy --cx --cy --lens --k
std::string json(double v);                      // finite numbers, null otherwise
std::string json(const std::string &s);
std::string jsonPose(const Pose &p);
std::string jsonCamera(const Camera &c);
std::string jsonVec(const std::vector<double> &v);
void writeText(const std::string &path, const std::string &text);  // "-" writes to standard output

struct PlyPoint { Vec3 p; uint8_t r, g, b; };
void writePly(const std::string &path, const std::vector<PlyPoint> &v, const std::vector<std::array<int, 3>> &f = {});

// SVG over an embedded PNG.
class Svg {
 public:
  Svg(int w, int h) : w_(w), h_(h) {}
  void image(const Img8 &im, int x, int y);
  void circle(double x, double y, double r, const std::string &stroke);
  void line(double x0, double y0, double x1, double y1, const std::string &stroke, double width = 1);
  void polygon(const std::vector<Vec2> &p, const std::string &stroke);
  void text(double x, double y, const std::string &s, const std::string &fill);
  void save(const std::string &path) const;

 private:
  int w_, h_;
  std::ostringstream body_;
};
Img8 flowColour(const Img &flow, double scale);

int cmdRender(const Args &a);
int cmdBoard(const Args &a);
int cmdDetect(const Args &a);
int cmdMatch(const Args &a);
int cmdCalibrate(const Args &a);
int cmdSfm(const Args &a);
int cmdStereo(const Args &a);
int cmdFlow(const Args &a);
int cmdStitch(const Args &a);
int cmdSegment(const Args &a);
int cmdMarker(const Args &a);
int cmdConvert(const Args &a);
int cmdSolve(const Args &a);
}  // namespace cli
