// DEFLATE (RFC 1951) and zlib (RFC 1950): a table-free inflater and an LZ77 + dynamic Huffman deflater.
#include "image/image.hpp"
#include <algorithm>
#include <iterator>
#include <array>
#include <cstring>

namespace plx {
namespace {
const int kLenBase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
const int kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
const int kDistBase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
const int kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
const int kClOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

struct BitIn {
  const uint8_t *p, *e;
  uint32_t buf = 0;
  int n = 0;
  uint32_t bits(int k) {
    while (n < k) {
      if (p == e) throw CodecError("deflate: truncated");
      buf |= uint32_t(*p++) << n;
      n += 8;
    }
    const uint32_t v = buf & ((1u << k) - 1);
    buf >>= k;
    n -= k;
    return v;
  }
};
struct Huff {
  std::array<uint16_t, 16> count{};
  std::vector<uint16_t> sym;
  void build(const uint8_t *len, int n, bool allowIncomplete) {
    count.fill(0);
    for (int i = 0; i < n; ++i) ++count[len[i]];
    count[0] = 0;
    int left = 1;
    for (int l = 1; l < 16; ++l) {
      left = left * 2 - count[l];
      if (left < 0) throw CodecError("deflate: over-subscribed code");
    }
    // An incomplete set is legal only for distances or literals with at most one code, of length one.
    int codes = 0;
    for (int l = 1; l < 16; ++l) codes += count[l];
    const bool lone = codes == 0 || (codes == 1 && count[1] == 1);
    if (left > 0 && !(allowIncomplete && lone)) throw CodecError("deflate: incomplete code");
    std::array<int, 17> off{};
    for (int l = 1; l < 16; ++l) off[l + 1] = off[l] + count[l];
    sym.assign(size_t(off[16]), 0);
    for (int i = 0; i < n; ++i)
      if (len[i]) sym[off[len[i]]++] = uint16_t(i);
  }
  int decode(BitIn &b) const {
    int code = 0, first = 0, idx = 0;
    for (int l = 1; l < 16; ++l) {
      code |= int(b.bits(1));
      const int c = count[l];
      if (code - c < first) return sym[size_t(idx + code - first)];
      idx += c;
      first = (first + c) << 1;
      code <<= 1;
    }
    throw CodecError("deflate: bad code");
  }
};
uint32_t adler(const std::vector<uint8_t> &v) {
  uint32_t a = 1, b = 0;
  for (uint8_t x : v) {
    a = (a + x) % 65521;
    b = (b + a) % 65521;
  }
  return (b << 16) | a;
}
}  // namespace

std::vector<uint8_t> inflateRaw(const uint8_t *p, size_t n, size_t maxOut) {
  BitIn b{p, p + n};
  std::vector<uint8_t> out;
  Huff fl, fd;
  uint8_t len[320];
  for (int i = 0; i < 288; ++i) len[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
  fl.build(len, 288, false);
  std::fill(len, len + 32, uint8_t(5));
  fd.build(len, 32, false);
  for (bool last = false; !last;) {
    last = b.bits(1);
    const uint32_t type = b.bits(2);
    if (type == 3) throw CodecError("deflate: bad block type");
    if (type == 0) {
      b.bits(b.n & 7);
      const uint32_t l = b.bits(16), nl = b.bits(16);
      if (l != (nl ^ 0xFFFFu)) throw CodecError("deflate: stored length");
      if (out.size() + l > maxOut) throw CodecError("deflate: output too large");
      for (uint32_t i = 0; i < l; ++i) out.push_back(uint8_t(b.bits(8)));
      continue;
    }
    Huff dl, dd;
    if (type == 2) {
      const int hl = int(b.bits(5)) + 257, hd = int(b.bits(5)) + 1, hc = int(b.bits(4)) + 4;
      if (hl > 286 || hd > 30) throw CodecError("deflate: bad counts");
      uint8_t cl[19] = {};
      for (int i = 0; i < hc; ++i) cl[kClOrder[i]] = uint8_t(b.bits(3));
      Huff hcl;
      hcl.build(cl, 19, false);
      int i = 0;
      while (i < hl + hd) {
        const int s = hcl.decode(b);
        if (s < 16) {
          len[i++] = uint8_t(s);
          continue;
        }
        int rep, v = 0;
        if (s == 16) {
          if (!i) throw CodecError("deflate: repeat without length");
          v = len[i - 1];
          rep = 3 + int(b.bits(2));
        } else {
          rep = s == 17 ? 3 + int(b.bits(3)) : 11 + int(b.bits(7));
        }
        if (i + rep > hl + hd) throw CodecError("deflate: too many lengths");
        while (rep--) len[i++] = uint8_t(v);
      }
      if (!len[256]) throw CodecError("deflate: no end code");
      dl.build(len, hl, true);
      dd.build(len + hl, hd, true);
    }
    const Huff &L = type == 2 ? dl : fl, &D = type == 2 ? dd : fd;
    for (;;) {
      const int s = L.decode(b);
      if (s < 256) {
        if (out.size() >= maxOut) throw CodecError("deflate: output too large");
        out.push_back(uint8_t(s));
      } else if (s == 256) {
        break;
      } else {
        if (s > 285) throw CodecError("deflate: bad length symbol");
        const int l = kLenBase[s - 257] + int(b.bits(kLenExtra[s - 257]));
        const int ds = D.decode(b);
        if (ds > 29) throw CodecError("deflate: bad distance symbol");
        const size_t dist = size_t(kDistBase[ds]) + b.bits(kDistExtra[ds]);
        if (dist > out.size()) throw CodecError("deflate: distance before start");
        if (out.size() + size_t(l) > maxOut) throw CodecError("deflate: output too large");
        for (int i = 0; i < l; ++i) out.push_back(out[out.size() - dist]);
      }
    }
  }
  return out;
}

namespace {
struct BitOut {
  std::vector<uint8_t> v;
  uint32_t buf = 0;
  int n = 0;
  void put(uint32_t x, int k) {
    buf |= x << n;
    n += k;
    while (n >= 8) {
      v.push_back(uint8_t(buf));
      buf >>= 8;
      n -= 8;
    }
  }
  void flush() {
    if (n) v.push_back(uint8_t(buf));
    buf = 0;
    n = 0;
  }
};
// Optimal length-limited code lengths by package-merge.
std::vector<uint8_t> codeLengths(const std::vector<uint32_t> &freq, int limit) {
  struct Item { uint64_t w; std::vector<int> syms; };
  std::vector<int> used;
  for (int i = 0; i < int(freq.size()); ++i)
    if (freq[i]) used.push_back(i);
  std::vector<uint8_t> len(freq.size(), 0);
  if (used.empty()) return len;
  if (used.size() == 1) {
    len[used[0]] = 1;
    return len;
  }
  std::stable_sort(used.begin(), used.end(), [&](int a, int b) { return freq[a] < freq[b]; });
  std::vector<Item> base;
  for (int s : used) base.push_back({freq[s], {s}});
  std::vector<Item> prev;
  for (int l = 0; l < limit; ++l) {
    std::vector<Item> packed;
    for (size_t i = 0; i + 1 < prev.size(); i += 2) {
      Item it{prev[i].w + prev[i + 1].w, prev[i].syms};
      it.syms.insert(it.syms.end(), prev[i + 1].syms.begin(), prev[i + 1].syms.end());
      packed.push_back(std::move(it));
    }
    std::vector<Item> merged;
    std::merge(base.begin(), base.end(), packed.begin(), packed.end(), std::back_inserter(merged),
               [](const Item &a, const Item &b) { return a.w < b.w; });
    prev = std::move(merged);
  }
  for (size_t i = 0; i < 2 * used.size() - 2; ++i)
    for (int s : prev[i].syms) ++len[s];
  return len;
}
std::vector<uint16_t> canonical(const std::vector<uint8_t> &len) {
  std::array<int, 17> cnt{}, next{};
  for (uint8_t l : len) ++cnt[l];
  cnt[0] = 0;
  for (int l = 1, c = 0; l <= 15; ++l) next[l] = c = (c + cnt[l - 1]) << 1;
  std::vector<uint16_t> out(len.size(), 0);
  for (size_t i = 0; i < len.size(); ++i)
    if (len[i]) {
      int c = next[len[i]]++, r = 0;
      for (int k = 0; k < len[i]; ++k) r |= ((c >> k) & 1) << (len[i] - 1 - k);
      out[i] = uint16_t(r);
    }
  return out;
}
int symbolFor(const int *base, int n, int v) { return int(std::upper_bound(base, base + n, v) - base) - 1; }
struct Tok { uint16_t len, dist; };  // dist 0: literal in len

void writeBlock(BitOut &o, const std::vector<Tok> &toks, bool last) {
  std::vector<uint32_t> fl(286, 0), fd(30, 0);
  for (const Tok &t : toks) {
    if (!t.dist) {
      ++fl[t.len];
    } else {
      ++fl[257 + symbolFor(kLenBase, 29, t.len)];
      ++fd[symbolFor(kDistBase, 30, t.dist)];
    }
  }
  ++fl[256];
  auto ll = codeLengths(fl, 15), dl = codeLengths(fd, 15);
  int hl = 286, hd = 30;
  while (hl > 257 && !ll[hl - 1]) --hl;
  while (hd > 1 && !dl[hd - 1]) --hd;
  std::vector<uint8_t> all(ll.begin(), ll.begin() + hl);
  all.insert(all.end(), dl.begin(), dl.begin() + hd);
  struct R { int s, extra, bits; };
  std::vector<R> rle;
  for (size_t i = 0; i < all.size();) {
    size_t j = i;
    while (j < all.size() && all[j] == all[i]) ++j;
    size_t run = j - i;
    if (all[i] == 0) {
      while (run >= 3) {
        const int k = int(std::min<size_t>(run, 138));
        rle.push_back(k < 11 ? R{17, k - 3, 3} : R{18, k - 11, 7});
        run -= size_t(k);
      }
    } else {
      rle.push_back({all[i], 0, 0});
      --run;
      while (run >= 3) {
        const int k = int(std::min<size_t>(run, 6));
        rle.push_back({16, k - 3, 2});
        run -= size_t(k);
      }
    }
    while (run--) rle.push_back({all[i], 0, 0});
    i = j;
  }
  std::vector<uint32_t> fc(19, 0);
  for (const R &r : rle) ++fc[r.s];
  auto cl = codeLengths(fc, 7);
  if (std::count_if(cl.begin(), cl.end(), [](uint8_t l) { return l > 0; }) == 1) {  // the code must be complete
    for (int s = 0; s < 19; ++s)
      if (!cl[s]) {
        cl[s] = 1;
        break;
      }
  }
  const auto cc = canonical(cl), lc = canonical(ll), dc = canonical(dl);
  int hc = 19;
  while (hc > 4 && !cl[kClOrder[hc - 1]]) --hc;
  o.put(last, 1);
  o.put(2, 2);
  o.put(uint32_t(hl - 257), 5);
  o.put(uint32_t(hd - 1), 5);
  o.put(uint32_t(hc - 4), 4);
  for (int i = 0; i < hc; ++i) o.put(cl[kClOrder[i]], 3);
  for (const R &r : rle) {
    o.put(cc[r.s], cl[r.s]);
    if (r.bits) o.put(uint32_t(r.extra), r.bits);
  }
  for (const Tok &t : toks) {
    if (!t.dist) {
      o.put(lc[t.len], ll[t.len]);
      continue;
    }
    const int s = symbolFor(kLenBase, 29, t.len), d = symbolFor(kDistBase, 30, t.dist);
    o.put(lc[257 + s], ll[257 + s]);
    o.put(uint32_t(t.len - kLenBase[s]), kLenExtra[s]);
    o.put(dc[d], dl[d]);
    o.put(uint32_t(t.dist - kDistBase[d]), kDistExtra[d]);
  }
  o.put(lc[256], ll[256]);
}
}  // namespace

std::vector<uint8_t> deflateRaw(const std::vector<uint8_t> &in) {
  BitOut o;
  const int n = int(in.size());
  std::vector<int> head(1 << 15, -1), prev(in.size(), -1);
  auto hash = [&](int i) { return ((in[i] << 10) ^ (in[i + 1] << 5) ^ in[i + 2]) & 0x7FFF; };
  auto longest = [&](int i, int &dist) {
    int best = 0;
    if (i + 3 > n) return 0;
    const int lim = std::min(258, n - i);
    int steps = 48;
    for (int j = head[hash(i)]; j >= 0 && i - j <= 32768 && steps--; j = prev[j]) {
      int l = 0;
      while (l < lim && in[j + l] == in[i + l]) ++l;
      if (l > best) {
        best = l;
        dist = i - j;
        if (l == lim) break;
      }
    }
    return best;
  };
  auto insert = [&](int i) {
    if (i + 3 > n) return;
    const int h = hash(i);
    prev[i] = head[h];
    head[h] = i;
  };
  std::vector<Tok> toks;
  int i = 0;
  while (i < n) {
    int dist = 0, len = longest(i, dist);
    insert(i);
    if (len >= 3 && i + 1 < n) {  // lazy match
      int d2 = 0;
      if (longest(i + 1, d2) > len) len = 0;
    }
    if (len < 3) {
      toks.push_back({in[i], 0});
      ++i;
    } else {
      toks.push_back({uint16_t(len), uint16_t(dist)});
      for (int k = 1; k < len; ++k) insert(i + k);
      i += len;
    }
    if (toks.size() >= 30000) {
      writeBlock(o, toks, i >= n);
      toks.clear();
      if (i >= n) {
        o.flush();
        return o.v;
      }
    }
  }
  writeBlock(o, toks, true);
  o.flush();
  return o.v;
}

std::vector<uint8_t> zlibDecompress(const std::vector<uint8_t> &in, size_t maxOut) {
  if (in.size() < 6) throw CodecError("zlib: truncated");
  if ((in[0] & 15) != 8 || (in[0] * 256 + in[1]) % 31 || (in[1] & 32)) throw CodecError("zlib: bad header");
  auto out = inflateRaw(in.data() + 2, in.size() - 6, maxOut);
  uint32_t a = 0;
  for (size_t i = in.size() - 4; i < in.size(); ++i) a = a << 8 | in[i];
  if (a != adler(out)) throw CodecError("zlib: checksum");
  return out;
}
std::vector<uint8_t> zlibCompress(const std::vector<uint8_t> &in) {
  std::vector<uint8_t> out{0x78, 0x9C};
  const auto d = deflateRaw(in);
  out.insert(out.end(), d.begin(), d.end());
  const uint32_t a = adler(in);
  for (int s = 24; s >= 0; s -= 8) out.push_back(uint8_t(a >> s));
  return out;
}
uint32_t crc32(const uint8_t *p, size_t n) {
  static const auto table = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      t[i] = c;
    }
    return t;
  }();
  uint32_t c = ~0u;
  for (size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 255] ^ (c >> 8);
  return ~c;
}
}  // namespace plx
