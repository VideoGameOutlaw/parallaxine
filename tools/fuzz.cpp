// Mutation fuzzing of every parser and hostile inputs for the solvers. Any escape other than CodecError is a crash.
#include "calib/calib.hpp"
#include "core/rng.hpp"
#include "energy/energy.hpp"
#include "geom/geom.hpp"
#include "image/image.hpp"
#include "motion/motion.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
using namespace plx;

namespace {
uint32_t be(const std::vector<uint8_t> &f, size_t p) { return uint32_t(f[p]) << 24 | uint32_t(f[p + 1]) << 16 | uint32_t(f[p + 2]) << 8 | f[p + 3]; }
void fixCrcs(std::vector<uint8_t> &f) {  // lets mutations reach the code behind the checksum
  for (size_t p = 8; p + 12 <= f.size();) {
    const uint32_t n = be(f, p);
    if (n > f.size() - p - 12) return;
    const uint32_t c = crc32(&f[p + 4], n + 4);
    for (int k = 0; k < 4; ++k) f[p + 8 + n + size_t(k)] = uint8_t(c >> (24 - 8 * k));
    p += n + 12;
  }
}
void mutate(Rng &g, std::vector<uint8_t> &f) {
  for (int k = 1 + g.below(6); k-- > 0 && !f.empty();) {
    const size_t i = size_t(g.below(int(f.size())));
    switch (g.below(6)) {
      case 0: f[i] ^= uint8_t(1 << g.below(8)); break;
      case 1: f[i] = uint8_t(g.next()); break;
      case 2: f.resize(i); break;
      case 3: f.insert(f.begin() + long(i), uint8_t(g.next())); break;
      case 4: f.erase(f.begin() + long(i)); break;
      default: f[i] = g.below(2) ? 255 : 0;
    }
  }
}
}  // namespace

int main(int argc, char **argv) {
  const long n = argc > 1 ? std::atol(argv[1]) : 20000;
  Rng g(argc > 2 ? uint64_t(std::atol(argv[2])) : 1);
  long ok = 0, rejected = 0, solved = 0;
  for (long it = 0; it < n; ++it) {
    Img8 im{1 + g.below(12), 1 + g.below(12), g.below(2) ? 1 : 3};
    for (auto &v : im.d) v = uint8_t(g.next() & 0xF3);
    std::vector<uint8_t> f;
    const int kind = g.below(5);
    if (kind == 0) f = encodePng(im);
    else if (kind == 1) f = encodePnm(im);
    else if (kind == 2) f = deflateRaw(im.d);
    else if (kind == 3) {  // a PNG of any declared format over random pixel data
      f = encodePng(im);
      const int types[5] = {0, 2, 3, 4, 6}, depths[5] = {1, 2, 4, 8, 16};
      f[24] = uint8_t(depths[g.below(5)]);
      f[25] = uint8_t(types[g.below(5)]);
      f[28] = uint8_t(g.below(2));
      fixCrcs(f);
    } else {
      f.resize(size_t(g.below(80)));
      for (auto &v : f) v = uint8_t(g.next());
    }
    if (kind != 4 && g.below(8)) mutate(g, f);
    if (g.below(2)) fixCrcs(f);
    for (int dec = 0; dec < 3; ++dec)
      try {
        if (dec == 0) decodePng(f);
        else if (dec == 1) decodePnm(f);
        else inflateRaw(f.data(), f.size(), 1 << 16);
        ++ok;
      } catch (const CodecError &) {
        ++rejected;
      }
    if (it % 20 == 0) {  // solvers on repeated, collinear, huge, zero and non-finite coordinates
      auto c = [&]() -> double {
        switch (g.below(8)) {
          case 0: return 0;
          case 1: return 1;
          case 2: return 1e12 * g.normal();
          case 3: return g.below(60) ? g.normal() : INFINITY;
          case 4: return g.below(60) ? g.normal() : NAN;
          default: return g.normal();
        }
      };
      Pts2 a, b;
      Pts3 X;
      const int m = 5 + g.below(4);
      for (int i = 0; i < m; ++i) {
        a.push_back(vec2(c(), c()));
        b.push_back(vec2(c(), c()));
        X.push_back(vec3(c(), c(), c()));
        if (i && g.below(4) == 0) {
          a[size_t(i)] = a[0];
          X[size_t(i)] = X[0];
        }
      }
      homographyDlt(a, b);
      fundamental7(Pts2(a.begin(), a.begin() + std::min(m, 7)), Pts2(b.begin(), b.begin() + std::min(m, 7)));
      if (m >= 8) fundamental8(a, b);
      essential5(Pts2(a.begin(), a.begin() + 5), Pts2(b.begin(), b.begin() + 5));
      const Vec3 r[3] = {hom(a[0]), hom(a[1]), hom(a[2])};
      p3p(r, X.data());
      pnpAll(X, a);
      alignPoints(X, X, true);
      Vec2 oa, ob;
      Mat3 F;
      for (int k = 0; k < 9; ++k) F[k] = g.normal();
      optimalCorrection(F, a[0], b[0], oa, ob);
      triangulateLinear({Pose{}, Pose{randomRotation(g), randomVec(g)}}, {a[0], b[0]});
      std::vector<CalibView> views(3, CalibView{X, a});
      calibrate(views, Lens(g.below(3)), 640, 480);
      RansacOptions o;
      o.maxIterations = 20;
      o.seed = g.next();
      ransacFundamental(a, b, o);
      ransacPnp(X, a, o);
      MatX C{1 + g.below(6), g.below(6)};
      for (double &v : C.a) v = g.below(4) ? c() : 1e18;
      hungarian(C);
      ++solved;
    }
  }
  std::printf("%ld inputs: %ld parses accepted, %ld rejected cleanly; %ld hostile solver rounds\n", n, ok, rejected, solved);
  return 0;
}
