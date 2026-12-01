#include "energy/energy.hpp"
#include <algorithm>
#include <array>

namespace plx {

void MaxFlow::arc(int a, int b, double cap, double rev) {
  a_.push_back({b, head_[size_t(a)], cap});
  head_[size_t(a)] = int(a_.size()) - 1;
  a_.push_back({a, head_[size_t(b)], rev});
  head_[size_t(b)] = int(a_.size()) - 1;
  orig_.push_back(cap);
}
bool MaxFlow::bfs(int s, int t) {
  std::fill(level_.begin(), level_.end(), -1);
  std::vector<int> q{s};
  level_[size_t(s)] = 0;
  for (size_t i = 0; i < q.size(); ++i)
    for (int e = head_[size_t(q[i])]; e >= 0; e = a_[size_t(e)].next)
      if (a_[size_t(e)].cap > 1e-12 && level_[size_t(a_[size_t(e)].to)] < 0) {
        level_[size_t(a_[size_t(e)].to)] = level_[size_t(q[i])] + 1;
        q.push_back(a_[size_t(e)].to);
      }
  return level_[size_t(t)] >= 0;
}
double MaxFlow::run(int s, int t) {
  double total = 0;
  std::vector<int> path;  // arcs of the current partial path; no recursion, so depth is not limited by the stack
  while (bfs(s, t)) {
    cur_ = head_;
    path.clear();
    int v = s;
    for (;;) {
      if (v == t) {
        double f = 1e300;
        for (int e : path) f = std::min(f, a_[size_t(e)].cap);
        total += f;
        size_t cut = 0;
        for (size_t i = path.size(); i-- > 0;) {
          a_[size_t(path[i])].cap -= f;
          a_[size_t(path[i] ^ 1)].cap += f;
          if (a_[size_t(path[i])].cap <= 1e-12) cut = i;
        }
        v = a_[size_t(path[cut] ^ 1)].to;  // retreat to the first saturated arc
        path.resize(cut);
        continue;
      }
      int &e = cur_[size_t(v)];
      while (e >= 0 && !(a_[size_t(e)].cap > 1e-12 && level_[size_t(a_[size_t(e)].to)] == level_[size_t(v)] + 1)) e = a_[size_t(e)].next;
      if (e >= 0) {
        path.push_back(e);
        v = a_[size_t(e)].to;
        continue;
      }
      if (v == s) break;
      level_[size_t(v)] = -2;  // dead end
      v = a_[size_t(path.back() ^ 1)].to;
      path.pop_back();
    }
  }
  flow_.resize(orig_.size());
  for (size_t k = 0; k < orig_.size(); ++k) flow_[k] = orig_[k] - a_[2 * k].cap;
  return total;
}

namespace {
const std::array<std::pair<int, int>, 4> kNb{{{1, 0}, {0, 1}, {1, 1}, {-1, 1}}};
template <class F> void forNeighbours(int w, int h, bool eight, F &&f) {
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (int k = 0; k < (eight ? 4 : 2); ++k) {
        const int xx = x + kNb[size_t(k)].first, yy = y + kNb[size_t(k)].second;
        if (xx >= 0 && xx < w && yy < h) f(y * w + x, yy * w + xx);
      }
}
}  // namespace

Img8 gridCut(int w, int h, const std::vector<double> &c0, const std::vector<double> &c1, const std::function<double(int, int)> &pw, double *energy, bool eight) {
  const int n = w * h;
  MaxFlow g(n + 2);
  double base = 0;
  for (int i = 0; i < n; ++i) {  // source side = label 1
    const double m = std::min(c0[size_t(i)], c1[size_t(i)]);
    base += m;
    g.arc(n, i, c0[size_t(i)] - m);
    g.arc(i, n + 1, c1[size_t(i)] - m);
  }
  forNeighbours(w, h, eight, [&](int a, int b) {
    const double v = pw(a, b);
    if (v > 0) g.arc(a, b, v, v);
  });
  const double f = g.run(n, n + 1);
  if (energy) *energy = f + base;
  Img8 out(w, h);
  for (int i = 0; i < n; ++i) out.d[size_t(i)] = g.sourceSide(i) ? 1 : 0;
  return out;
}

double mrfEnergy(int w, int h, int labels, const std::vector<double> &un, const std::function<double(int, int)> &wt, const std::function<double(int, int)> &ds,
                 const std::vector<int> &l) {
  double e = 0;
  for (int i = 0; i < w * h; ++i) e += un[size_t(i) * size_t(labels) + size_t(l[size_t(i)])];
  forNeighbours(w, h, false, [&](int a, int b) { e += wt(a, b) * ds(l[size_t(a)], l[size_t(b)]); });
  return e;
}

MrfResult alphaExpansion(int w, int h, int labels, const std::vector<double> &un, const std::function<double(int, int)> &wt, const std::function<double(int, int)> &ds,
                         int maxSweeps) {
  const int n = w * h;
  MrfResult r;
  r.label.assign(size_t(n), 0);
  for (int i = 0; i < n; ++i)
    for (int k = 1; k < labels; ++k)
      if (un[size_t(i) * size_t(labels) + size_t(k)] < un[size_t(i) * size_t(labels) + size_t(r.label[size_t(i)])]) r.label[size_t(i)] = k;
  r.energy = mrfEnergy(w, h, labels, un, wt, ds, r.label);
  for (r.sweeps = 1; r.sweeps <= maxSweeps; ++r.sweeps) {
    bool changed = false;
    for (int a = 0; a < labels; ++a) {
      // x = 0 keeps the label, x = 1 takes alpha; pairwise terms by Kolmogorov and Zabih's construction
      std::vector<double> keep(static_cast<size_t>(n)), take(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) {
        keep[size_t(i)] = un[size_t(i) * size_t(labels) + size_t(r.label[size_t(i)])];
        take[size_t(i)] = un[size_t(i) * size_t(labels) + size_t(a)];
      }
      struct E { int p, q; double c; };
      std::vector<E> es;
      forNeighbours(w, h, false, [&](int p, int q) {
        const double k = wt(p, q);
        if (k <= 0) return;
        const int lp = r.label[size_t(p)], lq = r.label[size_t(q)];
        const double A = k * ds(lp, lq), B = k * ds(lp, a), C = k * ds(a, lq);  // D = 0
        // E = A + (C - A) xp + (0 - C) xq + (B + C - A) (1 - xp) xq
        take[size_t(p)] += C - A;
        keep[size_t(q)] += A;
        take[size_t(q)] += A - C;
        es.push_back({p, q, std::max(0.0, B + C - A)});
      });
      MaxFlow g(n + 2);
      for (int i = 0; i < n; ++i) {
        const double m = std::min(keep[size_t(i)], take[size_t(i)]);
        g.arc(n, i, keep[size_t(i)] - m);  // source side = take alpha
        g.arc(i, n + 1, take[size_t(i)] - m);
      }
      for (const E &e : es) g.arc(e.q, e.p, e.c);  // paid when q takes alpha and p keeps
      g.run(n, n + 1);
      auto l = r.label;
      for (int i = 0; i < n; ++i)
        if (g.sourceSide(i)) l[size_t(i)] = a;
      const double e = mrfEnergy(w, h, labels, un, wt, ds, l);
      if (e < r.energy - 1e-9) {
        r.energy = e;
        r.label = l;
        changed = true;
      }
    }
    if (!changed) break;
  }
  return r;
}

Img8 segmentStrokes(const Img &rgb, const Img8 &marks, double lambda, int rounds) {
  const int w = rgb.w, h = rgb.h, n = w * h;
  // colour models: 16^3 histograms smoothed over neighbouring bins, learnt from strokes, then from the result
  auto bin = [&](int i, int c) { return std::clamp(int(rgb.d[size_t(i * rgb.ch + std::min(c, rgb.ch - 1))] * 16), 0, 15); };
  double beta = 0, cnt = 0;
  auto d2 = [&](int a, int b) {
    double s = 0;
    for (int c = 0; c < rgb.ch; ++c) {
      const double e = double(rgb.d[size_t(a * rgb.ch + c)] - rgb.d[size_t(b * rgb.ch + c)]);
      s += e * e;
    }
    return s;
  };
  forNeighbours(w, h, true, [&](int a, int b) {
    beta += d2(a, b);
    ++cnt;
  });
  beta = beta > 0 ? cnt / (2 * beta) : 0;
  Img8 lab(w, h);
  for (int round = 0; round < rounds; ++round) {
    std::vector<double> H[2];
    double tot[2] = {0, 0};
    for (auto &v : H) v.assign(4096, 0.05);
    for (int i = 0; i < n; ++i) {
      const int m = marks.d[size_t(i)];
      const bool use = m != 0 || round > 0;
      if (!use) continue;
      const int k = m == 2 ? 1 : m == 1 ? 0 : lab.d[size_t(i)];
      const double wgt = m ? 1 : 0.25;
      const int r = bin(i, 0), g = bin(i, 1), b = bin(i, 2);
      for (int dr = -1; dr <= 1; ++dr)
        for (int dg = -1; dg <= 1; ++dg)
          for (int db = -1; db <= 1; ++db) {
            const int R = r + dr, G = g + dg, B = b + db;
            if (R < 0 || G < 0 || B < 0 || R > 15 || G > 15 || B > 15) continue;
            const double f = wgt / (1 << (std::abs(dr) + std::abs(dg) + std::abs(db)));
            H[k][size_t(R * 256 + G * 16 + B)] += f;
          }
    }
    for (int k = 0; k < 2; ++k)
      for (double v : H[k]) tot[k] += v;
    std::vector<double> c0(static_cast<size_t>(n)), c1(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      const size_t b = size_t(bin(i, 0) * 256 + bin(i, 1) * 16 + bin(i, 2));
      const double p0 = H[0][b] / tot[0], p1 = H[1][b] / tot[1];
      c0[size_t(i)] = -std::log(p0 / (p0 + p1));
      c1[size_t(i)] = -std::log(p1 / (p0 + p1));
      if (marks.d[size_t(i)] == 1) c1[size_t(i)] = 1e6;
      if (marks.d[size_t(i)] == 2) c0[size_t(i)] = 1e6;
    }
    lab = gridCut(w, h, c0, c1, [&](int a, int b) {
      const bool diag = std::abs(a % w - b % w) == 1 && std::abs(a / w - b / w) == 1;
      return lambda * std::exp(-beta * d2(a, b)) / (diag ? 1.41421356 : 1.0);
    });
  }
  return lab;
}
}  // namespace plx
