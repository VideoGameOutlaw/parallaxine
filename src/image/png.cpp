// PNG and PNM containers.
#include "image/image.hpp"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <memory>

namespace plx {
namespace {
const uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
constexpr int kMaxSide = 16384;
constexpr int64_t kMaxPixels = 64 << 20;
uint32_t be32(const uint8_t *p) { return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]; }
int paeth(int a, int b, int c) {
  const int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}
void unfilter(uint8_t *row, const uint8_t *up, size_t n, size_t bpp, int type) {
  for (size_t i = 0; i < n; ++i) {
    const int a = i >= bpp ? row[i - bpp] : 0, b = up ? up[i] : 0, c = up && i >= bpp ? up[i - bpp] : 0;
    int v = 0;
    switch (type) {
      case 0: break;
      case 1: v = a; break;
      case 2: v = b; break;
      case 3: v = (a + b) / 2; break;
      case 4: v = paeth(a, b, c); break;
      default: throw CodecError("png: bad filter");
    }
    row[i] = uint8_t(row[i] + v);
  }
}
}  // namespace

Img8 decodePng(const std::vector<uint8_t> &f) {
  if (f.size() < 8 || std::memcmp(f.data(), kSig, 8)) throw CodecError("png: signature");
  size_t p = 8;
  int w = 0, h = 0, depth = 0, type = 0, lace = 0;
  std::vector<uint8_t> idat, plte, trns;
  bool end = false;
  while (!end) {
    if (p + 12 > f.size()) throw CodecError("png: truncated");
    const uint32_t n = be32(&f[p]);
    if (n > f.size() - p - 12) throw CodecError("png: chunk length");
    const uint8_t *t = &f[p + 4], *d = t + 4;
    if (crc32(t, n + 4) != be32(d + n)) throw CodecError("png: crc");
    auto is = [&](const char *s) { return !std::memcmp(t, s, 4); };
    if (!w && !is("IHDR")) throw CodecError("png: IHDR first");
    if (is("IHDR")) {
      if (w || n != 13) throw CodecError("png: IHDR");
      const uint32_t ww = be32(d), hh = be32(d + 4);
      if (!ww || !hh || ww > kMaxSide || hh > kMaxSide || int64_t(ww) * hh > kMaxPixels) throw CodecError("png: size");
      w = int(ww);
      h = int(hh);
      depth = d[8];
      type = d[9];
      lace = d[12];
      const bool ok = (type == 0 && (depth == 1 || depth == 2 || depth == 4 || depth == 8 || depth == 16)) ||
                      (type == 3 && (depth == 1 || depth == 2 || depth == 4 || depth == 8)) ||
                      ((type == 2 || type == 4 || type == 6) && (depth == 8 || depth == 16));
      if (!ok || d[10] || d[11] || lace > 1) throw CodecError("png: format");
    } else if (is("IDAT")) {
      idat.insert(idat.end(), d, d + n);
    } else if (is("PLTE")) {
      if (n % 3 || n > 768) throw CodecError("png: PLTE");
      plte.assign(d, d + n);
    } else if (is("tRNS")) {
      trns.assign(d, d + n);
    } else if (is("IEND")) {
      end = true;
    } else if (!(t[0] & 32)) {
      throw CodecError("png: unknown critical chunk");
    }
    p += n + 12;
  }
  if (type == 3 && plte.empty()) throw CodecError("png: no palette");
  const int samples = type == 2 ? 3 : type == 4 ? 2 : type == 6 ? 4 : 1;
  const size_t bits = size_t(samples) * size_t(depth), bpp = std::max<size_t>(1, bits / 8);
  struct Pass { int x0, y0, dx, dy; };
  static const Pass adam[7] = {{0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8}, {2, 0, 4, 4}, {0, 2, 2, 4}, {1, 0, 2, 2}, {0, 1, 1, 2}};
  static const Pass whole[1] = {{0, 0, 1, 1}};
  const Pass *passes = lace ? adam : whole;
  const int np = lace ? 7 : 1;
  size_t need = 0;
  for (int k = 0; k < np; ++k) {
    const int pw = (w - passes[k].x0 + passes[k].dx - 1) / passes[k].dx, ph = (h - passes[k].y0 + passes[k].dy - 1) / passes[k].dy;
    if (pw > 0 && ph > 0) need += (1 + (size_t(pw) * bits + 7) / 8) * size_t(ph);
  }
  std::vector<uint8_t> raw = zlibDecompress(idat, need);
  if (raw.size() != need) throw CodecError("png: data size");
  const bool alpha = type == 4 || type == 6 || (type == 3 && !trns.empty());
  const int ch = alpha ? 4 : type == 0 ? 1 : 3;
  Img8 out(w, h, ch);
  size_t off = 0;
  for (int k = 0; k < np; ++k) {
    const Pass &ps = passes[k];
    const int pw = (w - ps.x0 + ps.dx - 1) / ps.dx, ph = (h - ps.y0 + ps.dy - 1) / ps.dy;
    if (pw <= 0 || ph <= 0) continue;
    const size_t stride = (size_t(pw) * bits + 7) / 8;
    const uint8_t *up = nullptr;
    for (int y = 0; y < ph; ++y) {
      uint8_t *row = &raw[off + 1];
      unfilter(row, up, stride, bpp, raw[off]);
      up = row;
      off += stride + 1;
      for (int x = 0; x < pw; ++x) {
        int s[4];
        for (int c = 0; c < samples; ++c) {
          if (depth == 16) {
            const int v = row[size_t(x * samples + c) * 2] * 256 + row[size_t(x * samples + c) * 2 + 1];
            s[c] = (v * 255 + 32767) / 65535;
          } else if (depth == 8) {
            s[c] = row[x * samples + c];
          } else {
            const int sh = 8 - depth * (x % (8 / depth) + 1);
            s[c] = (row[x * depth / 8] >> sh) & ((1 << depth) - 1);
            if (type == 0) s[c] = s[c] * 255 / ((1 << depth) - 1);
          }
        }
        uint8_t *q = &out.at(ps.x0 + x * ps.dx, ps.y0 + y * ps.dy);
        if (type == 3) {
          if (size_t(s[0]) * 3 + 2 >= plte.size()) throw CodecError("png: palette index");
          for (int c = 0; c < 3; ++c) q[c] = plte[size_t(s[0]) * 3 + size_t(c)];
          if (alpha) q[3] = size_t(s[0]) < trns.size() ? trns[size_t(s[0])] : 255;
        } else if (type == 4) {
          q[0] = q[1] = q[2] = uint8_t(s[0]);
          q[3] = uint8_t(s[1]);
        } else {
          for (int c = 0; c < samples; ++c) q[c] = uint8_t(s[c]);
        }
      }
    }
  }
  return out;
}

std::vector<uint8_t> encodePng(const Img8 &im) {
  if (im.w < 1 || im.h < 1 || (im.ch != 1 && im.ch != 3 && im.ch != 4)) throw CodecError("png: cannot encode this shape");
  const size_t stride = size_t(im.w) * size_t(im.ch), bpp = size_t(im.ch);
  std::vector<uint8_t> raw;
  raw.reserve((stride + 1) * size_t(im.h));
  std::vector<uint8_t> line(stride), best(stride);
  for (int y = 0; y < im.h; ++y) {
    const uint8_t *row = &im.d[size_t(y) * stride], *up = y ? row - stride : nullptr;
    long bestSum = -1;
    int bt = 0;
    for (int t = 0; t < 5; ++t) {  // minimum sum of absolute differences
      long sum = 0;
      for (size_t i = 0; i < stride; ++i) {
        const int a = i >= bpp ? row[i - bpp] : 0, b = up ? up[i] : 0, c = up && i >= bpp ? up[i - bpp] : 0;
        const int v = t == 0 ? 0 : t == 1 ? a : t == 2 ? b : t == 3 ? (a + b) / 2 : paeth(a, b, c);
        line[i] = uint8_t(row[i] - v);
        sum += std::abs(int(int8_t(line[i])));
      }
      if (bestSum < 0 || sum < bestSum) {
        bestSum = sum;
        bt = t;
        best = line;
      }
    }
    raw.push_back(uint8_t(bt));
    raw.insert(raw.end(), best.begin(), best.end());
  }
  std::vector<uint8_t> out(kSig, kSig + 8);
  auto put32 = [&](uint32_t v) {
    for (int s = 24; s >= 0; s -= 8) out.push_back(uint8_t(v >> s));
  };
  auto chunk = [&](const char *name, const std::vector<uint8_t> &d) {
    put32(uint32_t(d.size()));
    const size_t at = out.size();
    out.insert(out.end(), name, name + 4);
    out.insert(out.end(), d.begin(), d.end());
    put32(crc32(&out[at], d.size() + 4));
  };
  std::vector<uint8_t> hd;
  for (uint32_t v : {uint32_t(im.w), uint32_t(im.h)})
    for (int s = 24; s >= 0; s -= 8) hd.push_back(uint8_t(v >> s));
  for (int v : {8, im.ch == 1 ? 0 : im.ch == 3 ? 2 : 6, 0, 0, 0}) hd.push_back(uint8_t(v));
  chunk("IHDR", hd);
  chunk("IDAT", zlibCompress(raw));
  chunk("IEND", {});
  return out;
}

Img8 decodePnm(const std::vector<uint8_t> &f) {
  if (f.size() < 3 || f[0] != 'P') throw CodecError("pnm: magic");
  const int kind = f[1] - '0';
  if (kind != 2 && kind != 3 && kind != 5 && kind != 6) throw CodecError("pnm: kind");
  size_t p = 2;
  auto num = [&]() {
    for (;;) {
      while (p < f.size() && std::isspace(f[p])) ++p;
      if (p < f.size() && f[p] == '#')
        while (p < f.size() && f[p] != '\n') ++p;
      else
        break;
    }
    if (p >= f.size() || !std::isdigit(f[p])) throw CodecError("pnm: number expected");
    int v = 0;
    while (p < f.size() && std::isdigit(f[p])) {
      v = v * 10 + (f[p++] - '0');
      if (v > 1 << 20) throw CodecError("pnm: number too large");
    }
    return v;
  };
  const int w = num(), h = num(), mx = num();
  if (w < 1 || h < 1 || w > kMaxSide || h > kMaxSide || mx < 1 || mx > 255) throw CodecError("pnm: header");
  const int ch = kind == 3 || kind == 6 ? 3 : 1;
  const size_t n = size_t(w) * size_t(h) * size_t(ch);
  if (kind >= 5) {
    ++p;
    if (p > f.size() || f.size() - p < n) throw CodecError("pnm: truncated");
  } else if (f.size() - p < n) {
    throw CodecError("pnm: truncated");
  }
  Img8 im(w, h, ch);
  for (size_t i = 0; i < n; ++i) {
    const int v = kind >= 5 ? f[p++] : num();
    if (v > mx) throw CodecError("pnm: value over maximum");
    im.d[i] = uint8_t(mx == 255 ? v : (v * 255 + mx / 2) / mx);
  }
  return im;
}
std::vector<uint8_t> encodePnm(const Img8 &im) {
  if (im.ch != 1 && im.ch != 3) throw CodecError("pnm: one or three channels");
  const std::string hd = std::string(im.ch == 1 ? "P5\n" : "P6\n") + std::to_string(im.w) + " " + std::to_string(im.h) + "\n255\n";
  std::vector<uint8_t> out(hd.begin(), hd.end());
  out.insert(out.end(), im.d.begin(), im.d.end());
  return out;
}
std::vector<uint8_t> readFile(const std::string &path) {
  std::unique_ptr<FILE, int (*)(FILE *)> f(std::fopen(path.c_str(), "rb"), std::fclose);
  if (!f) throw CodecError("cannot open " + path);
  std::vector<uint8_t> out;
  uint8_t buf[65536];
  for (size_t n; (n = std::fread(buf, 1, sizeof buf, f.get())) > 0;) out.insert(out.end(), buf, buf + n);
  return out;
}
void writeFile(const std::string &path, const std::vector<uint8_t> &data) {
  std::unique_ptr<FILE, int (*)(FILE *)> f(std::fopen(path.c_str(), "wb"), std::fclose);
  if (!f || std::fwrite(data.data(), 1, data.size(), f.get()) != data.size()) throw CodecError("cannot write " + path);
}
Img8 loadImage(const std::string &path) {
  const auto f = readFile(path);
  return f.size() > 1 && f[0] == 'P' ? decodePnm(f) : decodePng(f);
}
void saveImage(const std::string &path, const Img8 &im) {
  const bool pnm = path.size() > 4 && (path.ends_with(".ppm") || path.ends_with(".pgm"));
  writeFile(path, pnm ? encodePnm(im) : encodePng(im));
}
}  // namespace plx
