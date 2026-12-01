#include "args.hpp"
#include "calib/calib.hpp"
#include "dense/dense.hpp"
#include "energy/energy.hpp"
#include "features/features.hpp"
#include "geom/geom.hpp"
#include "motion/motion.hpp"
#include "sfm/sfm.hpp"
#include <algorithm>
#include <cstdio>

namespace cli {
namespace {
bool ends(const std::string &s, const char *e) { return s.ends_with(e); }
Img gray(const Img8 &im) { return toGray(toFloat(im)); }
Img8 rgb8(const Img8 &im) {  // drop alpha so every writer accepts it
  if (im.ch != 4) return im;
  Img8 o(im.w, im.h, 3);
  for (int y = 0; y < im.h; ++y)
    for (int x = 0; x < im.w; ++x)
      for (int c = 0; c < 3; ++c) o.at(x, y, c) = im.at(x, y, c);
  return o;
}
void images(const Args &a, size_t lo, size_t hi) {
  if (a.pos.size() < lo || a.pos.size() > hi) throw UsageError("expected " + std::to_string(lo) + (hi > lo ? " to " + std::to_string(hi) : "") + " images");
}
void sameSize(const Img8 &a, const Img8 &b) {
  if (a.w != b.w || a.h != b.h) throw CodecError("the images must have the same size");
}
}  // namespace

int cmdDetect(const Args &a) {
  images(a, 1, 1);
  const std::string kind = a.str("kind", "dog"), out = a.need("out");
  const int count = a.integer("count", 500, 1, 20000), cols = a.integer("cols", 8, 2, 40), rows = a.integer("rows", 5, 2, 40);
  a.finish();
  const Img8 im = rgb8(loadImage(a.pos[0]));
  const Img g = gray(im);
  std::string js = "{\"kind\":" + json(kind) + ",\"items\":[";
  Svg svg(im.w, im.h);
  svg.image(im, 0, 0);
  size_t n = 0;
  auto item = [&](const std::vector<double> &v) { js += (n++ ? "," : "") + jsonVec(v); };
  if (kind == "edges") {
    const Img8 e = canny(g, 1.2, 0.02, 0.05);
    if (ends(out, ".png")) {
      saveImage(out, e);
      return 0;
    }
    for (int y = 0; y < e.h; ++y)
      for (int x = 0; x < e.w; ++x)
        if (e.at(x, y)) item({double(x), double(y)});
  } else if (kind == "dog" || kind == "orb") {
    std::vector<Keypoint> kp;
    std::vector<Desc> d;
    std::vector<Bits> b;
    DogParams p;
    p.maxCount = count;
    if (kind == "dog") detectDog(g, p, kp, d);
    else detectOrb(g, 8, count, kp, b);
    for (auto &k : kp) {
      item({k.x, k.y, k.scale, k.angle, double(k.response)});
      const double r = kind == "dog" ? 3 * k.scale : 7 * k.scale;
      svg.circle(k.x, k.y, r, "#d9480f");
      svg.line(k.x, k.y, k.x + r * std::cos(k.angle), k.y + r * std::sin(k.angle), "#d9480f");
    }
  } else if (kind == "harris" || kind == "fast") {
    auto c = kind == "harris" ? harris(g, 1.5, 0.01, 4, count) : fast9(g, 0.06, 3);
    if (int(c.size()) > count) c.resize(size_t(count));
    for (auto &k : c) {
      item({k.x, k.y, double(k.score)});
      svg.circle(k.x, k.y, 3, "#0b7285");
    }
  } else if (kind == "lines") {
    for (auto &l : houghLines(canny(g, 1.2, 0.02, 0.05), 30, std::min(count, 40))) {
      item({l.rho, l.theta, double(l.votes)});
      const double c = std::cos(l.theta), s = std::sin(l.theta), r = im.w + im.h;
      svg.line(c * l.rho - s * r, s * l.rho + c * r, c * l.rho + s * r, s * l.rho - c * r, "#c2255c");
    }
  } else if (kind == "mser") {
    for (auto &r : mser(toByte(g), 6, 40, im.w * im.h / 4, 0.25)) {
      item({r.cx, r.cy, double(r.area), double(r.level), r.variation});
      std::vector<Vec2> p;
      const double xx = r.cov(0, 0), xy = r.cov(0, 1), yy = r.cov(1, 1), th = 0.5 * std::atan2(2 * xy, xx - yy), d = std::hypot((xx - yy) / 2, xy);
      const double A = 2 * std::sqrt(std::max(0.0, (xx + yy) / 2 + d)), B = 2 * std::sqrt(std::max(0.0, (xx + yy) / 2 - d));
      for (int k = 0; k < 32; ++k) {
        const double u = A * std::cos(k * M_PI / 16), v = B * std::sin(k * M_PI / 16);
        p.push_back(vec2(r.cx + std::cos(th) * u - std::sin(th) * v, r.cy + std::sin(th) * u + std::cos(th) * v));
      }
      svg.polygon(p, "#5f3dc4");
    }
  } else if (kind == "board") {
    const Pts2 p = findCheckerboard(g, cols, rows);
    for (size_t i = 0; i < p.size(); ++i) {
      item({p[i][0], p[i][1]});
      svg.circle(p[i][0], p[i][1], 3, "#e03131");
      if (i) svg.line(p[i - 1][0], p[i - 1][1], p[i][0], p[i][1], "#f59f00");
    }
  } else {
    throw UsageError("--kind must be dog, orb, harris, fast, edges, lines, mser or board");
  }
  if (ends(out, ".svg")) svg.save(out);
  else writeText(out, js + "]}\n");
  std::fprintf(stderr, "%zu %s\n", n, kind.c_str());
  return n ? 0 : 1;
}

int cmdMatch(const Args &a) {
  images(a, 2, 2);
  const std::string kind = a.str("kind", "dog"), model = a.str("model", "fundamental"), svgPath = a.str("svg", ""), js = a.str("json", "");
  const double thr = a.num("threshold", 1.5, 0.01, 100);
  const uint64_t seed = uint64_t(a.integer("seed", 1, 0, 1 << 30));
  a.finish();
  const Img8 ia = rgb8(loadImage(a.pos[0])), ib = rgb8(loadImage(a.pos[1]));
  std::vector<Keypoint> ka, kb;
  std::vector<Match> m;
  if (kind == "dog") {
    std::vector<Desc> da, db;
    detectDog(gray(ia), DogParams{}, ka, da);
    detectDog(gray(ib), DogParams{}, kb, db);
    m = matchDesc(da, db, 0.8, true, seed);
  } else if (kind == "orb") {
    std::vector<Bits> da, db;
    detectOrb(gray(ia), 8, 1200, ka, da);
    detectOrb(gray(ib), 8, 1200, kb, db);
    m = matchBits(da, db, 0.85, 64, true, seed);
  } else {
    throw UsageError("--kind must be dog or orb");
  }
  Pts2 p, q;
  std::vector<std::pair<float, int>> ord;
  for (size_t i = 0; i < m.size(); ++i) {
    p.push_back(vec2(ka[size_t(m[i].a)].x, ka[size_t(m[i].a)].y));
    q.push_back(vec2(kb[size_t(m[i].b)].x, kb[size_t(m[i].b)].y));
    ord.push_back({m[i].ratio, int(i)});
  }
  std::sort(ord.begin(), ord.end());
  RansacOptions o;
  o.threshold = thr;
  o.seed = seed;
  for (auto &e : ord) o.order.push_back(e.second);
  std::vector<char> in(m.size(), 1);
  Mat3 M{};
  std::string status = "none";
  int it = 0;
  if (model == "fundamental") {
    const auto r = fundamentalWithDegeneracy(p, q, o);
    const char *names[4] = {"failed", "general", "plane and parallax", "planar"};
    status = names[r.status];
    M = r.status == DegenResult::planar ? r.H : r.F;
    in = r.status == DegenResult::failed ? std::vector<char>(m.size(), 0) : r.inlier;
  } else if (model == "homography") {
    const auto r = ransacHomography(p, q, o);
    status = r.ok ? "homography" : "failed";
    M = r.model;
    in = r.ok ? r.inlier : std::vector<char>(m.size(), 0);
    it = r.iterations;
  } else if (model != "none") {
    throw UsageError("--model must be none, fundamental or homography");
  }
  const int good = int(std::count(in.begin(), in.end(), 1));
  if (!svgPath.empty()) {
    Svg s(ia.w + ib.w, std::max(ia.h, ib.h));
    s.image(ia, 0, 0);
    s.image(ib, ia.w, 0);
    for (size_t i = 0; i < m.size(); ++i) s.line(p[i][0], p[i][1], ia.w + q[i][0], q[i][1], in[i] ? "#2f9e44" : "#e03131", in[i] ? 0.8 : 0.4);
    s.save(svgPath);
  }
  if (!js.empty()) {
    std::string t = "{\"keypoints\":[" + std::to_string(ka.size()) + "," + std::to_string(kb.size()) + "],\"status\":" + json(status) + ",\"iterations\":" + std::to_string(it) +
                    ",\"model\":" + jsonVec({M.a.begin(), M.a.end()}) + ",\"matches\":[";
    for (size_t i = 0; i < m.size(); ++i) t += (i ? "," : "") + jsonVec({p[i][0], p[i][1], q[i][0], q[i][1], double(in[i])});
    writeText(js, t + "]}\n");
  }
  std::printf("%zu and %zu keypoints, %zu matches, %d inliers, %s\n", ka.size(), kb.size(), m.size(), good, status.c_str());
  return good ? 0 : 1;
}

int cmdCalibrate(const Args &a) {
  images(a, 3, 60);
  const int cols = a.integer("cols", 8, 3, 40), rows = a.integer("rows", 5, 3, 40);
  const double cell = a.num("cell", 1, 1e-6, 1e6);
  const std::string lensName = a.str("lens", "radtan"), js = a.str("json", "-");
  Lens lens = Lens::radtan;
  if (lensName == "pinhole") lens = Lens::pinhole;
  else if (lensName == "fisheye") lens = Lens::fisheye;
  else if (lensName != "radtan") throw UsageError("--lens must be pinhole, radtan or fisheye");
  a.finish();
  std::vector<CalibView> views;
  int w = 0, h = 0;
  for (auto &f : a.pos) {
    const Img8 im = loadImage(f);
    if (w && (im.w != w || im.h != h)) throw CodecError("all images must have the same size");
    w = im.w;
    h = im.h;
    CalibView v;
    v.x = findCheckerboard(gray(im), cols, rows);
    std::fprintf(stderr, "%s: %s\n", f.c_str(), v.x.empty() ? "no board" : "board found");
    if (v.x.empty()) continue;
    for (int j = 0; j < rows; ++j)
      for (int i = 0; i < cols; ++i) v.X.push_back(vec3(i * cell, j * cell, 0));
    views.push_back(v);
  }
  const auto c = calibrate(views, lens, w, h);
  if (!c.ok) throw CodecError("calibration failed: fewer than three boards, or views that do not determine the camera");
  std::vector<double> sd;
  for (int i = 0; i < c.covariance.r; ++i) sd.push_back(std::sqrt(c.covariance(i, i)));
  std::string t = "{\"camera\":" + jsonCamera(c.cam) + ",\"views\":" + std::to_string(views.size()) + ",\"rms\":" + json(c.rms) + ",\"sigma\":" + json(c.sigma) + ",\"stddev\":" + jsonVec(sd) + ",\"poses\":[";
  for (size_t i = 0; i < c.poses.size(); ++i) t += (i ? "," : "") + jsonPose(c.poses[i]);
  writeText(js, t + "]}\n");
  return 0;
}

int cmdSfm(const Args &a) {
  images(a, 2, 40);
  const std::string ply = a.str("ply", ""), js = a.str("json", "");
  SfmOptions o;
  o.seed = uint64_t(a.integer("seed", 1, 0, 1 << 30));
  std::vector<SfmImage> im;
  std::vector<Img8> pics;
  for (auto &f : a.pos) {
    pics.push_back(rgb8(loadImage(f)));
    SfmImage s;
    s.cam = cameraFrom(a, pics.back().w, pics.back().h);
    if (im.empty()) a.finish();
    DogParams p;
    p.maxCount = 1200;
    detectDog(gray(pics.back()), p, s.kp, s.desc);
    im.push_back(std::move(s));
  }
  const auto r = incrementalSfm(im, matchAllPairs(im, o), o);
  for (auto &l : r.log) std::fprintf(stderr, "%s\n", l.c_str());
  if (!r.ok) throw CodecError("no pair of images could start a reconstruction");
  if (!ply.empty()) {
    std::vector<PlyPoint> v;
    for (size_t k = 0; k < r.points.size(); ++k) {
      const auto [i, kp] = r.tracks[k].obs[0];
      const Img8 &p = pics[size_t(i)];
      const int x = std::clamp(int(im[size_t(i)].kp[size_t(kp)].x), 0, p.w - 1), y = std::clamp(int(im[size_t(i)].kp[size_t(kp)].y), 0, p.h - 1);
      v.push_back({r.points[k], p.at(x, y, 0), p.at(x, y, p.ch == 1 ? 0 : 1), p.at(x, y, p.ch == 1 ? 0 : 2)});
    }
    for (size_t i = 0; i < r.poses.size(); ++i)
      if (r.registered[i]) v.push_back({r.poses[i].centre(), 255, 0, 0});
    writePly(ply, v);
  }
  if (!js.empty()) {
    std::string t = "{\"rms\":" + json(r.rms) + ",\"points\":" + std::to_string(r.points.size()) + ",\"views\":[";
    for (size_t i = 0; i < r.poses.size(); ++i)
      t += (i ? "," : "") + std::string("{\"image\":") + json(a.pos[i]) + ",\"registered\":" + (r.registered[i] ? "true" : "false") + ",\"pose\":" + jsonPose(r.poses[i]) + "}";
    writeText(js, t + "]}\n");
  }
  std::printf("%d of %zu views, %zu points, rms %.3f px\n", int(std::count(r.registered.begin(), r.registered.end(), 1)), im.size(), r.points.size(), r.rms);
  return 0;
}

int cmdStereo(const Args &a) {
  images(a, 2, 2);
  const Img8 l = rgb8(loadImage(a.pos[0])), r = rgb8(loadImage(a.pos[1]));
  sameSize(l, r);
  SgmOptions o;
  o.maxDisparity = a.integer("max", 64, 4, 256);
  const double base = a.num("baseline", 1, 1e-9, 1e9);
  const std::string out = a.need("out"), ply = a.str("ply", "");
  const Camera cam = cameraFrom(a, l.w, l.h);
  a.finish();
  if (cam.lens != Lens::pinhole) throw UsageError("stereo expects rectified pinhole images");
  const auto d = sgm(gray(l), gray(r), o);
  Img vis(l.w, l.h, 3);
  size_t n = 0;
  std::vector<PlyPoint> v;
  for (int y = 0; y < l.h; ++y)
    for (int x = 0; x < l.w; ++x) {
      const double s = double(d.disparity.at(x, y));
      if (s < 0) continue;  // black
      ++n;
      const Vec3 c = hsvToRgb(0.68 * (1 - s / o.maxDisparity), 0.85, 0.35 + 0.65 * s / o.maxDisparity);
      for (int k = 0; k < 3; ++k) vis.at(x, y, k) = float(c[k]);
      if (s > 0.5) {
        const double z = cam.fx * base / s;
        v.push_back({vec3((x - cam.cx) / cam.fx * z, (y - cam.cy) / cam.fy * z, z), l.at(x, y, 0), l.at(x, y, l.ch == 1 ? 0 : 1), l.at(x, y, l.ch == 1 ? 0 : 2)});
      }
    }
  saveImage(out, toByte(vis));
  if (!ply.empty()) writePly(ply, v);
  std::printf("%.1f%% of pixels matched\n", 100.0 * double(n) / double(l.w * l.h));
  return n ? 0 : 1;
}

int cmdFlow(const Args &a) {
  images(a, 2, 2);
  const Img8 p = rgb8(loadImage(a.pos[0])), q = rgb8(loadImage(a.pos[1]));
  sameSize(p, q);
  const std::string out = a.need("out"), svgPath = a.str("svg", "");
  const double scale = a.num("scale", 0, 0, 1e4);
  a.finish();
  const Img f = tvl1Flow(gray(p), gray(q), FlowOptions{});
  saveImage(out, flowColour(f, scale));
  double s = 0;
  for (int y = 0; y < f.h; ++y)
    for (int x = 0; x < f.w; ++x) s += std::hypot(double(f.at(x, y, 0)), double(f.at(x, y, 1)));
  if (!svgPath.empty()) {
    Svg v(p.w, p.h);
    v.image(p, 0, 0);
    for (int y = 6; y < f.h; y += 12)
      for (int x = 6; x < f.w; x += 12) v.line(x, y, x + double(f.at(x, y, 0)), y + double(f.at(x, y, 1)), "#f03e3e", 1.2);
    v.save(svgPath);
  }
  std::printf("mean motion %.3f px\n", s / (f.w * f.h));
  return 0;
}

int cmdStitch(const Args &a) {
  images(a, 2, 24);
  const std::string out = a.need("out");
  const int width = a.integer("width", 800, 64, 4096), bands = a.integer("bands", 4, 1, 7);
  const double f = a.num("f", 0, 0, 1e6);
  a.finish();
  std::vector<Img> rgb, g;
  for (auto &p : a.pos) {
    const Img8 im = rgb8(loadImage(p));
    if (!rgb.empty() && (im.w != rgb[0].w || im.h != rgb[0].h)) throw CodecError("all images must have the same size");
    rgb.push_back(toFloat(im));
    g.push_back(toGray(rgb.back()));
  }
  const auto pairs = matchPanorama(g, 1);
  if (pairs.empty()) throw CodecError("no overlapping images found");
  const Pano p = solvePanorama(int(rgb.size()), rgb[0].w, rgb[0].h, pairs, f);
  const Img o = renderPanorama(rgb, p, width, bands);
  saveImage(out, toByte(o));
  std::printf("%d of %zu images, %zu pairs, focal %.2f px, rms %.3f px, output %dx%d\n", int(std::count(p.used.begin(), p.used.end(), 1)), rgb.size(), pairs.size(), p.focal, p.rms, o.w, o.h);
  return 0;
}

int cmdSegment(const Args &a) {
  images(a, 1, 1);
  const std::string mode = a.str("mode", "slic"), out = a.need("out"), marksPath = a.str("marks", "");
  const int regions = a.integer("regions", 200, 2, 5000);
  const double lambda = a.num("lambda", 8, 0, 1000);
  a.finish();
  const Img8 src = rgb8(loadImage(a.pos[0]));
  Img im = toFloat(src);
  if (mode == "strokes") {
    if (marksPath.empty()) throw UsageError("--mode strokes needs --marks");
    const Img8 mi = loadImage(marksPath);
    sameSize(mi, src);
    Img8 marks(src.w, src.h);
    const Img mg = gray(mi);
    int fg = 0, bg = 0;
    for (size_t i = 0; i < marks.d.size(); ++i) {
      marks.d[i] = mg.d[i] > 0.9f ? 2 : mg.d[i] < 0.1f ? 1 : 0;
      fg += marks.d[i] == 2;
      bg += marks.d[i] == 1;
    }
    if (!fg || !bg) throw CodecError("the marks need both white (object) and black (background) pixels");
    Img8 l = segmentStrokes(im, marks, lambda);
    size_t n = 0;
    for (auto &v : l.d) {
      n += v;
      v = v ? 255 : 0;
    }
    saveImage(out, l);
    std::printf("%zu object pixels\n", n);
  } else if (mode == "slic") {
    const ImgI l = slic(im, regions, 12);
    Img8 o = src;
    int n = 0;
    for (int y = 0; y < im.h; ++y)
      for (int x = 0; x < im.w; ++x) {
        n = std::max(n, l.at(x, y) + 1);
        if ((x + 1 < im.w && l.at(x, y) != l.at(x + 1, y)) || (y + 1 < im.h && l.at(x, y) != l.at(x, y + 1)))
          for (int c = 0; c < o.ch; ++c) o.at(x, y, c) = c == 0 ? 240 : 40;
      }
    saveImage(out, o);
    std::printf("%d superpixels\n", n);
  } else if (mode == "meanshift") {
    saveImage(out, toByte(meanShift(im, 6, 0.12)));
  } else {
    throw UsageError("--mode must be strokes, slic or meanshift");
  }
  return 0;
}

int cmdMarker(const Args &a) {
  if (a.pos.empty()) throw UsageError("marker needs draw, list or detect");
  if (a.pos[0] == "list") {
    a.finish();
    for (int i = 0; i < kMarkerCount; ++i) std::printf("%d %09llx\n", i, static_cast<unsigned long long>(markerCodes()[size_t(i)]));
    return 0;
  }
  if (a.pos[0] == "draw") {
    const int id = a.integer("id", 0, 0, kMarkerCount - 1), cell = a.integer("pixels", 24, 2, 200);
    const std::string out = a.need("out");
    a.finish();
    saveImage(out, toByte(drawMarker(id, cell)));
    return 0;
  }
  if (a.pos[0] != "detect" || a.pos.size() != 2) throw UsageError("marker detect needs one image");
  const std::string out = a.str("out", "-");
  a.finish();
  const Img8 im = rgb8(loadImage(a.pos[1]));
  const auto hits = findMarkers(gray(im));
  std::string t = "{\"markers\":[";
  Svg s(im.w, im.h);
  s.image(im, 0, 0);
  for (size_t i = 0; i < hits.size(); ++i) {
    const auto &h = hits[i];
    std::vector<double> c;
    for (auto &p : h.corner) {
      c.push_back(p[0]);
      c.push_back(p[1]);
    }
    t += (i ? "," : "") + std::string("{\"id\":") + std::to_string(h.code.id) + ",\"errors\":" + std::to_string(h.code.errors) + ",\"corners\":" + jsonVec(c) + "}";
    s.polygon({h.corner[0], h.corner[1], h.corner[2], h.corner[3]}, "#e8590c");
    s.circle(h.corner[0][0], h.corner[0][1], 4, "#1971c2");
    s.text(h.corner[0][0] + 6, h.corner[0][1] - 4, "id " + std::to_string(h.code.id), "#e8590c");
  }
  if (ends(out, ".svg")) s.save(out);
  else writeText(out, t + "]}\n");
  return hits.empty() ? 1 : 0;
}

int cmdConvert(const Args &a) {
  if (a.pos.size() != 2) throw UsageError("convert needs an input and an output");
  a.finish();
  Img8 im = loadImage(a.pos[0]);
  if (ends(a.pos[1], ".ppm") || ends(a.pos[1], ".pgm")) im = rgb8(im);
  saveImage(a.pos[1], im);
  return 0;
}
}  // namespace cli
