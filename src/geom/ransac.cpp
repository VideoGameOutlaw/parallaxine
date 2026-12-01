#include "geom/geom.hpp"
#include <algorithm>
#include <numeric>

namespace plx {

double ransacTrials(int inliers, int n, int m, double conf) {
  double p = 1;
  for (int j = 0; j < m; ++j) {
    if (inliers - j <= 0) return 1e300;
    p *= double(inliers - j) / double(n - j);
  }
  if (p >= 1 - 1e-12) return 1;
  return std::ceil(std::log(1 - conf) / std::log1p(-p));
}

Sampler::Sampler(int n, int m, const RansacOptions &o) : n_(n), m_(m), pool_(o.order.empty() ? n : m), o_(o), g_(o.seed) {
  if (!o.order.empty()) {  // PROSAC: T_N = 200000 draws, T_m = T_N prod (m-i)/(N-i)
    tn_ = 200000;
    for (int i = 0; i < m; ++i) tn_ *= double(m - i) / double(n - i);
  }
}
const std::vector<int> &Sampler::draw() {
  ++t_;
  idx_.clear();
  auto pick = [&](int limit) {
    for (;;) {
      const int k = g_.below(limit);
      const int id = o_.order.empty() ? k : o_.order[size_t(k)];
      if (std::find(idx_.begin(), idx_.end(), id) == idx_.end()) {
        idx_.push_back(id);
        return;
      }
    }
  };
  if (!o_.order.empty() && pool_ < n_) {
    while (pool_ < n_ && double(t_) > tpool_) {  // growth function
      const double next = tn_ * double(pool_ + 1) / double(pool_ + 1 - m_);
      tpool_ += std::ceil(next - tn_);
      tn_ = next;
      ++pool_;
    }
  }
  if (!o_.order.empty() && pool_ < n_) {
    idx_.push_back(o_.order[size_t(pool_ - 1)]);
    if (pool_ > m_) {
      while (int(idx_.size()) < m_) pick(pool_ - 1);
    } else {
      idx_.assign(o_.order.begin(), o_.order.begin() + m_);
    }
  } else {
    while (int(idx_.size()) < m_) pick(n_);
  }
  return idx_;
}

namespace {
template <class P> std::vector<P> take(const std::vector<P> &v, const std::vector<int> &id) {
  std::vector<P> o;
  o.reserve(id.size());
  for (int i : id) o.push_back(v[size_t(i)]);
  return o;
}
}  // namespace

RansacResult<Mat3> ransacHomography(const Pts2 &a, const Pts2 &b, const RansacOptions &o) {
  using Ids = std::vector<int>;
  return ransac<Mat3>(
      int(a.size()), 4,
      [&](const Ids &id) -> std::vector<Mat3> {
        // orientation must be kept by every triple of the sample
        for (int s = 0; s < 4; ++s) {
          const Vec2 p = a[size_t(id[size_t(s)])], q = a[size_t(id[size_t((s + 1) % 4)])], r = a[size_t(id[size_t((s + 2) % 4)])];
          const Vec2 u = b[size_t(id[size_t(s)])], v = b[size_t(id[size_t((s + 1) % 4)])], w = b[size_t(id[size_t((s + 2) % 4)])];
          const double x = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
          const double y = (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0]);
          if (x * y <= 0) return {};
        }
        const auto h = homographyDlt(take(a, id), take(b, id));
        return h ? std::vector<Mat3>{*h} : std::vector<Mat3>{};
      },
      [&](const Mat3 &H, int i) { return transfer2(H, a[size_t(i)], b[size_t(i)]); },
      [&](const Mat3 &, const Ids &id) -> std::optional<Mat3> {
        const auto p = take(a, id), q = take(b, id);
        auto h = homographyDlt(p, q);
        if (h) h = refineHomography(*h, p, q);
        return h;
      },
      o);
}
RansacResult<Mat3> ransacFundamental(const Pts2 &a, const Pts2 &b, const RansacOptions &o) {
  using Ids = std::vector<int>;
  return ransac<Mat3>(
      int(a.size()), 7, [&](const Ids &id) { return fundamental7(take(a, id), take(b, id)); },
      [&](const Mat3 &F, int i) { return sampson2(F, a[size_t(i)], b[size_t(i)]); },
      [&](const Mat3 &F, const Ids &id) -> std::optional<Mat3> {
        if (id.size() < 8) return std::nullopt;
        return refineFundamental(F, take(a, id), take(b, id));
      },
      o);
}
RansacResult<Pose> ransacEssential(const Pts2 &a, const Pts2 &b, const RansacOptions &o) {
  using Ids = std::vector<int>;
  auto r = ransac<Pose>(
      int(a.size()), 5,
      [&](const Ids &id) {
        const auto p = take(a, id), q = take(b, id);
        std::vector<Pose> out;
        for (const Mat3 &E : essential5(p, q)) {
          int front = 0;
          const Pose c = recoverPose(E, p, q, &front);
          if (front == 5) out.push_back(c);
        }
        return out;
      },
      [&](const Pose &p, int i) { return sampson2(essentialOf(p), a[size_t(i)], b[size_t(i)]); },
      [&](const Pose &p, const Ids &id) -> std::optional<Pose> {
        if (id.size() < 6) return std::nullopt;
        return refineEssential(p, take(a, id), take(b, id));
      },
      o);
  if (r.ok) {
    std::vector<int> in;
    for (size_t i = 0; i < a.size(); ++i)
      if (r.inlier[i]) in.push_back(int(i));
    r.model = recoverPose(essentialOf(r.model), take(a, in), take(b, in));
  }
  return r;
}
RansacResult<Pose> ransacPnp(const Pts3 &X, const Pts2 &x, const RansacOptions &o) {
  using Ids = std::vector<int>;
  return ransac<Pose>(
      int(X.size()), 3,
      [&](const Ids &id) {
        Vec3 r[3], p[3];
        for (int i = 0; i < 3; ++i) {
          r[i] = hom(x[size_t(id[size_t(i)])]);
          p[i] = X[size_t(id[size_t(i)])];
        }
        return p3p(r, p);
      },
      [&](const Pose &p, int i) {
        const Vec3 c = p * X[size_t(i)];
        if (c[2] <= 1e-9) return 1e300;
        const Vec2 d = dehom(c) - x[size_t(i)];
        return d.dot(d);
      },
      [&](const Pose &p, const Ids &id) -> std::optional<Pose> {
        if (id.size() < 4) return std::nullopt;
        return refinePose(p, take(X, id), take(x, id));
      },
      o);
}
RansacResult<Similarity> ransacSimilarity(const Pts3 &a, const Pts3 &b, bool withScale, const RansacOptions &o) {
  using Ids = std::vector<int>;
  return ransac<Similarity>(
      int(a.size()), 3,
      [&](const Ids &id) {
        const auto s = alignPoints(take(a, id), take(b, id), withScale);
        return s ? std::vector<Similarity>{*s} : std::vector<Similarity>{};
      },
      [&](const Similarity &s, int i) {
        const Vec3 d = s * a[size_t(i)] - b[size_t(i)];
        return d.dot(d);
      },
      [&](const Similarity &, const Ids &id) { return alignPoints(take(a, id), take(b, id), withScale); }, o);
}

DegenResult fundamentalWithDegeneracy(const Pts2 &a, const Pts2 &b, const RansacOptions &o) {
  DegenResult r;
  const int n = int(a.size());
  const auto f = ransacFundamental(a, b, o);
  if (!f.ok) return r;
  r.F = f.model;
  r.inlier = f.inlier;
  RansacOptions ho = o;
  ho.order.clear();
  ho.threshold = 2 * o.threshold;
  const auto h = ransacHomography(a, b, ho);
  if (!h.ok) {
    r.status = DegenResult::general;
    return r;
  }
  r.H = h.model;
  r.planeInliers = h.inliers;
  // F is constrained by the plane alone to rank six; it needs off-plane support to mean anything.
  int off = 0;
  for (int i = 0; i < n; ++i) off += f.inlier[size_t(i)] && transfer2(h.model, a[size_t(i)], b[size_t(i)]) > 9 * ho.threshold * ho.threshold;
  if (h.inliers < 0.5 * f.inliers) {
    r.status = DegenResult::general;
    return r;
  }
  // plane and parallax: each off-plane match gives a line through the epipole e' of F = [e']x H
  std::vector<int> cand;
  for (int i = 0; i < n; ++i)
    if (transfer2(h.model, a[size_t(i)], b[size_t(i)]) > 9 * ho.threshold * ho.threshold) cand.push_back(i);
  auto countOff = [&](const Mat3 &F) {
    int c = 0;
    for (int i : cand) c += sampson2(F, a[size_t(i)], b[size_t(i)]) < o.threshold * o.threshold;
    return c;
  };
  int best = countOff(r.F);
  Mat3 bestF = r.F;
  Rng g(o.seed + 5);
  for (int it = 0; it < 2000 && cand.size() >= 2; ++it) {
    const int i = cand[size_t(g.below(int(cand.size())))], k = cand[size_t(g.below(int(cand.size())))];
    if (i == k) continue;
    const Vec3 l = cross(normalized(h.model * hom(a[size_t(i)])), hom(b[size_t(i)])), m = cross(normalized(h.model * hom(a[size_t(k)])), hom(b[size_t(k)]));
    const Vec3 e = cross(normalized(l), normalized(m));
    if (e.norm() < 1e-9) continue;
    Mat3 F = skew(normalized(e)) * h.model;
    F = F / F.norm();
    const int c = countOff(F);
    if (c > best) {
      best = c;
      bestF = F;
    }
  }
  // Off-plane outliers fall on a two-parameter epipole by chance; demand clear support above that.
  const int minOff = std::max(7, int(0.2 * double(cand.size())));
  if (best < minOff) {
    r.status = DegenResult::planar;
    r.inlier = h.inlier;
    return r;
  }
  Pts2 p, q;
  for (int i = 0; i < n; ++i)
    if (sampson2(bestF, a[size_t(i)], b[size_t(i)]) < o.threshold * o.threshold) {
      p.push_back(a[size_t(i)]);
      q.push_back(b[size_t(i)]);
    }
  r.F = refineFundamental(bestF, p, q);
  for (int i = 0; i < n; ++i) r.inlier[size_t(i)] = sampson2(r.F, a[size_t(i)], b[size_t(i)]) < o.threshold * o.threshold;
  r.status = off > 0.5 * f.inliers ? DegenResult::general : DegenResult::planeParallax;
  return r;
}
}  // namespace plx
