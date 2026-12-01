#include "core/parallel.hpp"
#include "features/features.hpp"
#include <algorithm>
#include <queue>

namespace plx {

KdForest::KdForest(const std::vector<float> &data, int dim, int trees, uint64_t seed)
    : data_(data), dim_(dim), n_(int(data.size()) / dim), trees_(size_t(trees)) {
  for (int t = 0; t < trees; ++t) {
    Rng g(seed * 31 + uint64_t(t));
    Tree &tr = trees_[size_t(t)];
    for (int i = 0; i < n_; ++i) tr.ids.push_back(i);
    if (n_) build(tr, 0, n_, g);
  }
}
int KdForest::build(Tree &t, int b, int e, Rng &g) {
  const int me = int(t.nodes.size());
  t.nodes.push_back({-1, -1, -1, b, e, 0});
  if (e - b <= 6) return me;
  // pick the split among the five dimensions of largest variance, measured on up to 100 points
  std::vector<std::pair<double, int>> var;
  const int m = std::min(100, e - b);
  for (int d = 0; d < dim_; ++d) {
    double s = 0, q = 0;
    for (int i = 0; i < m; ++i) {
      const double v = double(data_[size_t(t.ids[size_t(b + i)]) * size_t(dim_) + size_t(d)]);
      s += v;
      q += v * v;
    }
    var.push_back({q / m - (s / m) * (s / m), d});
  }
  const size_t top = std::min<size_t>(5, var.size());
  std::partial_sort(var.begin(), var.begin() + long(top), var.end(), [](auto &x, auto &y) { return x.first > y.first; });
  const int d = trees_.size() == 1 ? var[0].second : var[size_t(g.below(int(top)))].second;
  auto val = [&](int id) { return data_[size_t(id) * size_t(dim_) + size_t(d)]; };
  const int mid = (b + e) / 2;
  std::nth_element(t.ids.begin() + b, t.ids.begin() + mid, t.ids.begin() + e, [&](int x, int y) {
    return val(x) != val(y) ? val(x) < val(y) : x < y;
  });
  const float split = val(t.ids[size_t(mid)]);
  const int l = build(t, b, mid, g), r = build(t, mid, e, g);
  t.nodes[size_t(me)].dim = d;
  t.nodes[size_t(me)].split = split;
  t.nodes[size_t(me)].left = l;
  t.nodes[size_t(me)].right = r;
  return me;
}
std::vector<KdForest::Hit> KdForest::knn(const float *q, int k, int maxChecks) const {
  std::vector<Hit> best;
  if (!n_ || k < 1) return best;
  const bool exact = maxChecks <= 0;
  struct Branch { float bound; int tree, node; std::vector<std::pair<int, float>> off; };
  // Bounds accumulate per dimension, so a dimension split twice is not counted twice.
  auto worse = [](const Branch &a, const Branch &b) {
    return a.bound != b.bound ? a.bound > b.bound : a.tree != b.tree ? a.tree > b.tree : a.node > b.node;
  };
  std::priority_queue<Branch, std::vector<Branch>, decltype(worse)> pq(worse);
  const int use = exact ? 1 : int(trees_.size());
  for (int t = 0; t < use; ++t) pq.push({0, t, 0, {}});
  std::vector<char> seen(size_t(n_), 0);
  int checks = 0;
  auto limit = [&] { return int(best.size()) < k ? 1e30f : best.back().d2; };
  while (!pq.empty()) {
    Branch br = pq.top();
    pq.pop();
    if (br.bound * 0.99999f > limit()) {
      if (exact) break;
      continue;
    }
    if (!exact && checks >= maxChecks && int(best.size()) >= k) break;
    const Tree &t = trees_[size_t(br.tree)];
    int n = br.node;
    while (t.nodes[size_t(n)].dim >= 0) {
      const Node &nd = t.nodes[size_t(n)];
      const float diff = q[nd.dim] - nd.split;
      Branch far = br;
      far.node = diff < 0 ? nd.right : nd.left;
      float old = 0;
      bool found = false;
      for (auto &o : far.off)
        if (o.first == nd.dim) {
          old = o.second;
          o.second = diff * diff;
          found = true;
        }
      if (!found) far.off.push_back({nd.dim, diff * diff});
      far.bound = br.bound - old + diff * diff;
      if (far.bound * 0.99999f <= limit()) pq.push(std::move(far));
      n = diff < 0 ? nd.left : nd.right;
    }
    const Node &leaf = t.nodes[size_t(n)];
    for (int i = leaf.begin; i < leaf.end; ++i) {
      const int id = t.ids[size_t(i)];
      if (seen[size_t(id)]) continue;
      seen[size_t(id)] = 1;
      ++checks;
      float d2 = 0;
      const float *p = &data_[size_t(id) * size_t(dim_)];
      for (int d = 0; d < dim_; ++d) d2 += (p[d] - q[d]) * (p[d] - q[d]);
      const Hit h{id, d2};
      auto lt = [](const Hit &a, const Hit &b) { return a.d2 != b.d2 ? a.d2 < b.d2 : a.id < b.id; };
      best.insert(std::upper_bound(best.begin(), best.end(), h, lt), h);
      if (int(best.size()) > k) best.pop_back();
    }
  }
  return best;
}

Lsh::Lsh(const std::vector<Bits> &data, int tables, int keyBits, uint64_t seed) : data_(data), bits_(keyBits) {
  Rng g(seed);
  for (int t = 0; t < tables; ++t) {
    std::vector<int> p;
    while (int(p.size()) < keyBits) {
      const int b = g.below(256);
      if (std::find(p.begin(), p.end(), b) == p.end()) p.push_back(b);
    }
    pos_.push_back(p);
    std::vector<std::pair<uint32_t, int>> e;
    for (size_t i = 0; i < data.size(); ++i) e.push_back({key(data[i], t), int(i)});
    std::sort(e.begin(), e.end());
    tab_.push_back(std::move(e));
  }
}
uint32_t Lsh::key(const Bits &b, int t) const {
  uint32_t k = 0;
  for (int i = 0; i < bits_; ++i) {
    const int p = pos_[size_t(t)][size_t(i)];
    k |= uint32_t((b[size_t(p / 64)] >> (p % 64)) & 1) << i;
  }
  return k;
}
std::vector<Lsh::Hit> Lsh::knn(const Bits &q, int k, int probes) const {
  std::vector<char> seen(data_.size(), 0);
  std::vector<Hit> best;
  auto scan = [&](int t, uint32_t key0) {
    const auto &e = tab_[size_t(t)];
    for (auto it = std::lower_bound(e.begin(), e.end(), std::make_pair(key0, -1)); it != e.end() && it->first == key0; ++it) {
      if (seen[size_t(it->second)]) continue;
      seen[size_t(it->second)] = 1;
      const Hit h{it->second, hamming(q, data_[size_t(it->second)])};
      auto lt = [](const Hit &a, const Hit &b) { return a.d != b.d ? a.d < b.d : a.id < b.id; };
      best.insert(std::upper_bound(best.begin(), best.end(), h, lt), h);
      if (int(best.size()) > k) best.pop_back();
    }
  };
  for (int t = 0; t < int(tab_.size()); ++t) {
    const uint32_t k0 = key(q, t);
    scan(t, k0);
    if (probes >= 1)
      for (int i = 0; i < bits_; ++i) scan(t, k0 ^ (1u << i));
    if (probes >= 2)
      for (int i = 0; i < bits_; ++i)
        for (int j = 0; j < i; ++j) scan(t, k0 ^ (1u << i) ^ (1u << j));
  }
  return best;
}

std::vector<Match> matchDesc(const std::vector<Desc> &a, const std::vector<Desc> &b, double ratio, bool mutual, uint64_t seed, int checks) {
  auto flat = [](const std::vector<Desc> &v) {
    std::vector<float> f;
    f.reserve(v.size() * 128);
    for (auto &d : v) f.insert(f.end(), d.begin(), d.end());
    return f;
  };
  const auto fa = flat(a), fb = flat(b);
  const KdForest tb(fb, 128, 4, seed);
  std::vector<std::vector<KdForest::Hit>> ab(a.size()), ba(b.size());
  parallelFor(int(a.size()), [&](int i) { ab[size_t(i)] = tb.knn(&fa[size_t(i) * 128], 2, checks); });
  if (mutual) {
    const KdForest ta(fa, 128, 4, seed + 1);
    parallelFor(int(b.size()), [&](int i) { ba[size_t(i)] = ta.knn(&fb[size_t(i) * 128], 1, checks); });
  }
  std::vector<Match> out;
  for (size_t i = 0; i < a.size(); ++i) {
    if (ab[i].empty()) continue;
    const auto &h = ab[i];
    const float r = h.size() > 1 ? std::sqrt(h[0].d2 / std::max(h[1].d2, 1e-12f)) : 0.0f;
    if (double(r) > ratio) continue;
    if (mutual && (ba[size_t(h[0].id)].empty() || ba[size_t(h[0].id)][0].id != int(i))) continue;
    out.push_back({int(i), h[0].id, std::sqrt(h[0].d2), r});
  }
  return out;
}
std::vector<Match> matchBits(const std::vector<Bits> &a, const std::vector<Bits> &b, double ratio, int maxDist, bool mutual, uint64_t seed) {
  const Lsh lb(b, 8, 12, seed), la(a, 8, 12, seed + 1);
  std::vector<std::vector<Lsh::Hit>> ab(a.size()), ba(mutual ? b.size() : 0);
  parallelFor(int(a.size()), [&](int i) { ab[size_t(i)] = lb.knn(a[size_t(i)], 2, 1); });
  if (mutual) parallelFor(int(b.size()), [&](int i) { ba[size_t(i)] = la.knn(b[size_t(i)], 1, 1); });
  std::vector<Match> out;
  for (size_t i = 0; i < a.size(); ++i) {
    const auto &h = ab[i];
    if (h.empty() || h[0].d > maxDist) continue;
    const float r = h.size() > 1 ? float(h[0].d) / float(std::max(1, h[1].d)) : 0.0f;
    if (double(r) > ratio) continue;
    if (mutual && (ba[size_t(h[0].id)].empty() || ba[size_t(h[0].id)][0].id != int(i))) continue;
    out.push_back({int(i), h[0].id, float(h[0].d), r});
  }
  return out;
}
}  // namespace plx
