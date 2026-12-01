#include "args.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>

namespace cli {

double parseNumber(const std::string &s, const std::string &what) {
  char *end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (s.empty() || *end || !std::isfinite(v)) throw UsageError(what + ": not a number: '" + s + "'");
  return v;
}
Args parse(int argc, char **argv, int from) {
  Args a;
  for (int i = from; i < argc; ++i) {
    const std::string s = argv[i];
    if (s.size() > 2 && s[0] == '-' && s[1] == '-') {
      const size_t eq = s.find('=');
      const std::string key = s.substr(2, eq == std::string::npos ? eq : eq - 2);
      if (eq != std::string::npos) {
        a.opt[key] = s.substr(eq + 1);
      } else {
        if (i + 1 >= argc) throw UsageError("--" + key + " needs a value");
        a.opt[key] = argv[++i];
      }
    } else {
      a.pos.push_back(s);
    }
  }
  return a;
}
double Args::num(const std::string &k, double d, double lo, double hi) const {
  if (!has(k)) return d;
  const double v = parseNumber(opt.at(k), "--" + k);
  if (v < lo || v > hi) throw UsageError("--" + k + " must be between " + json(lo) + " and " + json(hi));
  return v;
}
int Args::integer(const std::string &k, int d, int lo, int hi) const {
  const double v = num(k, d, lo, hi);
  if (v != std::floor(v)) throw UsageError("--" + k + " must be a whole number");
  return int(v);
}
std::vector<double> Args::list(const std::string &k, size_t n, std::vector<double> d) const {
  if (!has(k)) return d;
  std::vector<double> out;
  std::stringstream ss(opt.at(k));
  for (std::string t; std::getline(ss, t, ',');) out.push_back(parseNumber(t, "--" + k));
  if ((n && out.size() != n) || out.size() > 8) throw UsageError("--" + k + " needs " + (n ? std::to_string(n) : "at most 8") + " comma-separated numbers");
  return out;
}
Vec3 Args::vec(const std::string &k, const Vec3 &d) const {
  const auto v = list(k, 3, {d[0], d[1], d[2]});
  return vec3(v[0], v[1], v[2]);
}
std::string Args::need(const std::string &k) const {
  if (!has(k)) throw UsageError("--" + k + " is required");
  return opt.at(k);
}
void Args::finish() const {
  for (auto &o : opt)
    if (!used.count(o.first)) throw UsageError("unknown option --" + o.first);
}

Camera cameraFrom(const Args &a, int w, int h) {
  Camera c;
  const std::string lens = a.str("lens", "pinhole");
  if (lens == "pinhole") c.lens = Lens::pinhole;
  else if (lens == "radtan") c.lens = Lens::radtan;
  else if (lens == "fisheye") c.lens = Lens::fisheye;
  else throw UsageError("--lens must be pinhole, radtan or fisheye");
  const double f = a.num("f", 0.9 * w, 1, 1e6);
  c.fx = a.num("fx", f, 1, 1e6);
  c.fy = a.num("fy", f, 1, 1e6);
  c.cx = a.num("cx", (w - 1) / 2.0, -1e6, 1e6);
  c.cy = a.num("cy", (h - 1) / 2.0, -1e6, 1e6);
  const auto k = a.list("k", 0, {});
  if (k.size() > size_t(Camera::distortionCount(c.lens))) throw UsageError("--k has more terms than the lens model");
  for (size_t i = 0; i < k.size(); ++i) c.k[i] = k[i];
  return c;
}

std::string json(double v) {
  if (!std::isfinite(v)) return "null";
  char b[40];
  std::snprintf(b, sizeof b, "%.12g", v);
  return b;
}
std::string json(const std::string &s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') (o += '\\') += c;
    else if (static_cast<unsigned char>(c) < 32) o += ' ';
    else o += c;
  }
  return o + "\"";
}
std::string jsonVec(const std::vector<double> &v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + json(v[i]);
  return s + "]";
}
std::string jsonPose(const Pose &p) {
  return "{\"R\":" + jsonVec({p.R.a.begin(), p.R.a.end()}) + ",\"t\":" + jsonVec({p.t[0], p.t[1], p.t[2]}) + "}";
}
std::string jsonCamera(const Camera &c) {
  const char *names[3] = {"pinhole", "radtan", "fisheye"};
  return std::string("{\"lens\":\"") + names[int(c.lens)] + "\",\"fx\":" + json(c.fx) + ",\"fy\":" + json(c.fy) + ",\"cx\":" + json(c.cx) + ",\"cy\":" + json(c.cy) +
         ",\"k\":" + jsonVec({c.k.begin(), c.k.begin() + Camera::distortionCount(c.lens)}) + "}";
}
void writeText(const std::string &path, const std::string &t) {
  if (path == "-") {
    std::cout << t;
    return;
  }
  writeFile(path, std::vector<uint8_t>(t.begin(), t.end()));
}
void writePly(const std::string &path, const std::vector<PlyPoint> &v, const std::vector<std::array<int, 3>> &f) {
  std::ostringstream o;
  o << "ply\nformat ascii 1.0\nelement vertex " << v.size()
    << "\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n";
  if (!f.empty()) o << "element face " << f.size() << "\nproperty list uchar int vertex_indices\n";
  o << "end_header\n";
  char b[120];
  for (auto &p : v) {
    std::snprintf(b, sizeof b, "%.6g %.6g %.6g %d %d %d\n", p.p[0], p.p[1], p.p[2], p.r, p.g, p.b);
    o << b;
  }
  for (auto &t : f) o << "3 " << t[0] << ' ' << t[1] << ' ' << t[2] << '\n';
  writeText(path, o.str());
}

void Svg::image(const Img8 &im, int x, int y) {
  static const char *e = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const auto p = encodePng(im);
  std::string b;
  for (size_t i = 0; i < p.size(); i += 3) {
    const uint32_t v = uint32_t(p[i]) << 16 | (i + 1 < p.size() ? p[i + 1] << 8 : 0) | (i + 2 < p.size() ? p[i + 2] : 0);
    b += e[v >> 18];
    b += e[v >> 12 & 63];
    b += i + 1 < p.size() ? e[v >> 6 & 63] : '=';
    b += i + 2 < p.size() ? e[v & 63] : '=';
  }
  body_ << "<image x=\"" << x - 0.5 << "\" y=\"" << y - 0.5 << "\" width=\"" << im.w << "\" height=\"" << im.h << "\" href=\"data:image/png;base64," << b << "\"/>\n";
}
void Svg::circle(double x, double y, double r, const std::string &s) {
  body_ << "<circle cx=\"" << json(x) << "\" cy=\"" << json(y) << "\" r=\"" << json(r) << "\" fill=\"none\" stroke=\"" << s << "\"/>\n";
}
void Svg::line(double x0, double y0, double x1, double y1, const std::string &s, double w) {
  body_ << "<line x1=\"" << json(x0) << "\" y1=\"" << json(y0) << "\" x2=\"" << json(x1) << "\" y2=\"" << json(y1) << "\" stroke=\"" << s << "\" stroke-width=\"" << json(w) << "\"/>\n";
}
void Svg::polygon(const std::vector<Vec2> &p, const std::string &s) {
  body_ << "<polygon fill=\"none\" stroke-width=\"1.5\" stroke=\"" << s << "\" points=\"";
  for (auto &q : p) body_ << json(q[0]) << ',' << json(q[1]) << ' ';
  body_ << "\"/>\n";
}
void Svg::text(double x, double y, const std::string &t, const std::string &f) {
  body_ << "<text x=\"" << json(x) << "\" y=\"" << json(y) << "\" font-family=\"monospace\" font-size=\"12\" fill=\"" << f << "\">" << t << "</text>\n";
}
void Svg::save(const std::string &path) const {
  std::ostringstream o;
  o << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"-0.5 -0.5 " << w_ << ' ' << h_ << "\" width=\"" << w_ << "\" height=\"" << h_ << "\">\n" << body_.str() << "</svg>\n";
  writeText(path, o.str());
}
Img8 flowColour(const Img &f, double scale) {
  Img o(f.w, f.h, 3);
  if (scale <= 0)
    for (int y = 0; y < f.h; ++y)
      for (int x = 0; x < f.w; ++x) scale = std::max(scale, std::hypot(double(f.at(x, y, 0)), double(f.at(x, y, 1))));
  for (int y = 0; y < f.h; ++y)
    for (int x = 0; x < f.w; ++x) {
      const double u = double(f.at(x, y, 0)), v = double(f.at(x, y, 1));
      const Vec3 c = hsvToRgb(std::atan2(v, u) / (2 * M_PI) + 0.5, std::min(1.0, std::hypot(u, v) / std::max(scale, 1e-9)), 1);
      for (int k = 0; k < 3; ++k) o.at(x, y, k) = float(c[k]);
    }
  return toByte(o);
}
}  // namespace cli
