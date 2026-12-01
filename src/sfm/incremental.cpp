// Incremental structure from motion over verified pairwise matches.
#include "sfm/sfm.hpp"
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <set>

namespace plx {
namespace {
std::string fmt(const char *f, double a, double b = 0, double c = 0, double d = 0) {
  char buf[160];
  std::snprintf(buf, sizeof buf, f, a, b, c, d);
  return buf;
}
double focalOf(const Camera &c) { return 0.5 * (c.fx + c.fy); }

struct Builder {
  const std::vector<SfmImage> &im;
  const SfmOptions &o;
  SfmResult r;
  std::vector<SfmResult::Track> tracks;        // candidate tracks
  std::vector<int> pointOf;                    // track -> point or -1
  std::vector<std::vector<int>> trackOf;       // image, keypoint -> track
  std::vector<std::vector<Vec2>> norm;         // normalised keypoints

  Builder(const std::vector<SfmImage> &images, const SfmOptions &opt) : im(images), o(opt) {
    r.registered.assign(im.size(), 0);
    r.poses.assign(im.size(), Pose{});
    for (const auto &i : im) {
      norm.emplace_back();
      for (const auto &k : i.kp) norm.back().push_back(normalise(i.cam, vec2(k.x, k.y)));
    }
  }
  Vec2 px(int i, int k) const { return vec2(im[size_t(i)].kp[size_t(k)].x, im[size_t(i)].kp[size_t(k)].y); }

  void buildTracks(const std::vector<PairMatches> &pairs) {
    std::vector<int> base{0};
    for (const auto &i : im) base.push_back(base.back() + int(i.kp.size()));
    std::vector<int> p(size_t(base.back()));
    std::iota(p.begin(), p.end(), 0);
    auto find = [&](int a) {
      while (p[size_t(a)] != a) a = p[size_t(a)] = p[size_t(p[size_t(a)])];
      return a;
    };
    for (const auto &pr : pairs)
      for (const Match &m : pr.m) {
        const int a = find(base[size_t(pr.a)] + m.a), b = find(base[size_t(pr.b)] + m.b);
        if (a != b) p[size_t(std::max(a, b))] = std::min(a, b);
      }
    std::map<int, std::vector<std::pair<int, int>>> sets;
    for (size_t i = 0; i < im.size(); ++i)
      for (size_t k = 0; k < im[i].kp.size(); ++k) sets[find(base[i] + int(k))].push_back({int(i), int(k)});
    trackOf.resize(im.size());
    for (size_t i = 0; i < im.size(); ++i) trackOf[i].assign(im[i].kp.size(), -1);
    for (auto &[root, v] : sets) {
      if (v.size() < 2) continue;
      std::set<int> images;
      for (auto &q : v) images.insert(q.first);
      if (images.size() != v.size()) continue;  // two keypoints of one image: inconsistent
      for (auto &q : v) trackOf[size_t(q.first)][size_t(q.second)] = int(tracks.size());
      tracks.push_back({v});
    }
    pointOf.assign(tracks.size(), -1);
  }
  double error(int point, int i, int k) const {
    const Vec3 q = r.poses[size_t(i)] * r.points[size_t(point)];
    if (q[2] <= 1e-6) return 1e9;
    return (im[size_t(i)].cam.project(q) - px(i, k)).norm();
  }
  double angle(const Vec3 &X, int i, int j) const {
    const Vec3 a = normalized(X - r.poses[size_t(i)].centre()), b = normalized(X - r.poses[size_t(j)].centre());
    return std::acos(std::clamp(a.dot(b), -1.0, 1.0));
  }
  int triangulateAll() {
    int added = 0;
    for (size_t t = 0; t < tracks.size(); ++t) {
      if (pointOf[t] >= 0) continue;
      std::vector<std::pair<int, int>> seen;
      for (auto &q : tracks[t].obs)
        if (r.registered[size_t(q.first)]) seen.push_back(q);
      if (seen.size() < 2) continue;
      // try the widest pair, then keep every view that agrees
      double ba = 0;
      Vec3 bx;
      for (size_t a = 0; a < seen.size(); ++a)
        for (size_t b = a + 1; b < seen.size(); ++b) {
          const std::vector<Pose> ps{r.poses[size_t(seen[a].first)], r.poses[size_t(seen[b].first)]};
          const Pts2 xs{norm[size_t(seen[a].first)][size_t(seen[a].second)], norm[size_t(seen[b].first)][size_t(seen[b].second)]};
          Vec3 X = triangulateLinear(ps, xs);
          if (!std::isfinite(X[0] + X[1] + X[2])) continue;
          X = triangulateRefine(ps, xs, X);
          const double an = angle(X, seen[a].first, seen[b].first);
          if (an <= ba || (ps[0] * X)[2] <= 0 || (ps[1] * X)[2] <= 0) continue;
          ba = an;
          bx = X;
        }
      if (ba < 0.02) continue;
      r.points.push_back(bx);
      const int id = int(r.points.size()) - 1;
      std::vector<std::pair<int, int>> keep;
      std::vector<Pose> ps;
      Pts2 xs;
      for (auto &q : seen)
        if (error(id, q.first, q.second) < 2 * o.pixelThreshold) {
          keep.push_back(q);
          ps.push_back(r.poses[size_t(q.first)]);
          xs.push_back(norm[size_t(q.first)][size_t(q.second)]);
        }
      if (keep.size() < 2) {
        r.points.pop_back();
        continue;
      }
      r.points.back() = triangulateRefine(ps, xs, bx);
      r.tracks.push_back({keep});
      pointOf[t] = id;
      ++added;
    }
    return added;
  }
  void adjust(bool last) {
    std::vector<int> view(im.size(), -1);
    BaProblem p;
    std::vector<int> back;
    for (size_t i = 0; i < im.size(); ++i)
      if (r.registered[i]) {
        view[i] = int(back.size());
        back.push_back(int(i));
        p.poses.push_back(r.poses[i]);
        p.camOf.push_back(int(p.cams.size()));
        p.cams.push_back(im[i].cam);
      }
    p.points = r.points;
    for (size_t k = 0; k < r.tracks.size(); ++k)
      for (auto &q : r.tracks[k].obs) p.obs.push_back({view[size_t(q.first)], int(k), px(q.first, q.second)});
    BaOptions bo;
    bo.loss = Loss::huber;
    bo.lossScale = 1.5;
    bo.gauge = Gauge::free;
    bo.maxIterations = last ? 60 : 12;
    bo.relTol = last ? 1e-9 : 1e-4;
    bundleAdjust(p, bo);
    for (size_t i = 0; i < back.size(); ++i) r.poses[size_t(back[i])] = p.poses[i];
    r.points = p.points;
  }
  int filter() {
    int dropped = 0;
    std::vector<SfmResult::Track> nt;
    Pts3 np;
    std::vector<int> remap(r.points.size(), -1);
    for (size_t k = 0; k < r.points.size(); ++k) {
      SfmResult::Track t;
      for (auto &q : r.tracks[k].obs) {
        if (error(int(k), q.first, q.second) < o.pixelThreshold)
          t.obs.push_back(q);
        else
          ++dropped;
      }
      double an = 0;
      for (size_t a = 0; a < t.obs.size(); ++a)
        for (size_t b = a + 1; b < t.obs.size(); ++b) an = std::max(an, angle(r.points[k], t.obs[a].first, t.obs[b].first));
      if (t.obs.size() < 2 || an < 0.015) continue;
      remap[k] = int(np.size());
      np.push_back(r.points[k]);
      nt.push_back(t);
    }
    for (int &p : pointOf) p = p < 0 ? -1 : remap[size_t(p)];
    r.points = np;
    r.tracks = nt;
    return dropped;
  }
};
}  // namespace

std::vector<PairMatches> matchAllPairs(const std::vector<SfmImage> &im, const SfmOptions &o) {
  std::vector<PairMatches> out;
  for (int a = 0; a < int(im.size()); ++a)
    for (int b = a + 1; b < int(im.size()); ++b) {
      auto m = matchDesc(im[size_t(a)].desc, im[size_t(b)].desc, 0.82, true, o.seed);
      if (int(m.size()) < o.minMatches) continue;
      Pts2 pa, pb;
      std::vector<std::pair<float, int>> q;
      for (size_t i = 0; i < m.size(); ++i) {
        const auto &ka = im[size_t(a)].kp[size_t(m[i].a)], &kb = im[size_t(b)].kp[size_t(m[i].b)];
        pa.push_back(normalise(im[size_t(a)].cam, vec2(ka.x, ka.y)));
        pb.push_back(normalise(im[size_t(b)].cam, vec2(kb.x, kb.y)));
        q.push_back({m[i].ratio, int(i)});
      }
      std::sort(q.begin(), q.end());
      RansacOptions ro;
      ro.threshold = o.pixelThreshold / focalOf(im[size_t(a)].cam);
      ro.seed = o.seed + uint64_t(a * 1000 + b);
      ro.maxIterations = 3000;
      for (auto &e : q) ro.order.push_back(e.second);
      const auto r = ransacEssential(pa, pb, ro);
      if (!r.ok || r.inliers < o.minMatches) continue;
      PairMatches pm{a, b, {}};
      for (size_t i = 0; i < m.size(); ++i)
        if (r.inlier[i]) pm.m.push_back(m[i]);
      out.push_back(std::move(pm));
    }
  return out;
}

SfmResult incrementalSfm(const std::vector<SfmImage> &im, const std::vector<PairMatches> &pairs, const SfmOptions &o) {
  Builder b(im, o);
  b.buildTracks(pairs);
  b.r.log.push_back(fmt("%.0f verified pairs, %.0f tracks", double(pairs.size()), double(b.tracks.size())));
  // initial pair: many matches that a homography cannot explain
  int bi = -1;
  double bs = 0;
  Pose bp;
  for (size_t k = 0; k < pairs.size(); ++k) {
    Pts2 pa, pb;
    for (const Match &m : pairs[k].m) {
      pa.push_back(b.norm[size_t(pairs[k].a)][size_t(m.a)]);
      pb.push_back(b.norm[size_t(pairs[k].b)][size_t(m.b)]);
    }
    RansacOptions ro;
    ro.threshold = o.pixelThreshold / focalOf(im[size_t(pairs[k].a)].cam);
    ro.seed = o.seed;
    ro.maxIterations = 1000;
    const auto h = ransacHomography(pa, pb, ro);
    const auto e = ransacEssential(pa, pb, ro);
    if (!e.ok) continue;
    std::vector<double> ang;
    for (size_t i = 0; i < pa.size(); ++i) {
      if (!e.inlier[i]) continue;
      const Vec3 u = normalized(e.model.R * hom(pa[i])), v = normalized(hom(pb[i]));
      ang.push_back(std::acos(std::clamp(u.dot(v), -1.0, 1.0)));
    }
    if (ang.size() < 20) continue;
    std::nth_element(ang.begin(), ang.begin() + long(ang.size() / 2), ang.end());
    const double med = ang[ang.size() / 2];
    const double score = e.inliers * (1 - 0.8 * double(h.inliers) / double(pa.size())) * std::min(med / 0.08, 1.0);
    if (score > bs) {
      bs = score;
      bi = int(k);
      bp = e.model;
    }
  }
  if (bi < 0) return b.r;
  const int a = pairs[size_t(bi)].a, c = pairs[size_t(bi)].b;
  b.r.poses[size_t(a)] = Pose{};
  b.r.poses[size_t(c)] = bp;
  b.r.registered[size_t(a)] = b.r.registered[size_t(c)] = 1;
  b.triangulateAll();
  b.adjust(false);
  b.filter();
  b.r.log.push_back(fmt("initial pair %.0f-%.0f, %.0f points", a, c, double(b.r.points.size())));
  std::vector<int> failed(im.size(), 0);
  for (;;) {
    int next = -1;
    size_t most = 0;
    for (size_t i = 0; i < im.size(); ++i) {
      if (b.r.registered[i] || failed[i] > 2) continue;
      size_t n = 0;
      for (int t : b.trackOf[i]) n += t >= 0 && b.pointOf[size_t(t)] >= 0;
      if (n > most) {
        most = n;
        next = int(i);
      }
    }
    if (next < 0 || most < 12) break;
    Pts3 X;
    Pts2 x;
    std::vector<std::pair<int, int>> ref;
    for (size_t k = 0; k < b.trackOf[size_t(next)].size(); ++k) {
      const int t = b.trackOf[size_t(next)][k];
      if (t < 0 || b.pointOf[size_t(t)] < 0) continue;
      X.push_back(b.r.points[size_t(b.pointOf[size_t(t)])]);
      x.push_back(b.norm[size_t(next)][k]);
      ref.push_back({int(k), b.pointOf[size_t(t)]});
    }
    RansacOptions ro;
    ro.threshold = 1.5 * o.pixelThreshold / focalOf(im[size_t(next)].cam);
    ro.seed = o.seed + uint64_t(next);
    ro.maxIterations = 3000;
    const auto p = ransacPnp(X, x, ro);
    if (!p.ok || p.inliers < 10 || p.inliers < 0.3 * double(X.size())) {
      failed[size_t(next)] += 1;
      b.r.log.push_back(fmt("image %.0f: pose rejected (%.0f of %.0f)", next, p.inliers, double(X.size())));
      continue;
    }
    b.r.poses[size_t(next)] = p.model;
    b.r.registered[size_t(next)] = 1;
    for (size_t i = 0; i < ref.size(); ++i)
      if (p.inlier[i]) b.r.tracks[size_t(ref[i].second)].obs.push_back({next, ref[i].first});
    const int added = b.triangulateAll();
    b.adjust(false);
    b.filter();
    b.r.log.push_back(fmt("image %.0f: %.0f of %.0f inliers, %.0f new points", next, p.inliers, double(X.size()), added));
  }
  for (int k = 0; k < 2; ++k) {
    b.triangulateAll();
    b.adjust(true);
    b.filter();
  }
  double s = 0;
  int n = 0;
  for (size_t k = 0; k < b.r.tracks.size(); ++k)
    for (auto &q : b.r.tracks[k].obs) {
      const double e = b.error(int(k), q.first, q.second);
      s += e * e;
      ++n;
    }
  b.r.rms = n ? std::sqrt(s / n) : 0;
  b.r.ok = n > 0;
  b.r.log.push_back(fmt("%.0f points, %.0f observations, rms %.3f px", double(b.r.points.size()), n, b.r.rms));
  return b.r;
}
}  // namespace plx
