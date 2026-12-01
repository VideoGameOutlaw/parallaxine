#include "motion/motion.hpp"
#include <algorithm>
#include <limits>

namespace plx {

BackgroundModel::BackgroundModel(int w, int h, double rate, double k) : w_(w), h_(h), rate_(rate), k_(k), g_(size_t(w) * size_t(h) * 3, G{0, 0, 0}) {}

Img8 BackgroundModel::update(const Img &im) {
  Img8 out(w_, h_);
  ++n_;
  const float a = float(std::max(rate_, 1.0 / n_)), v0 = 0.02f * 0.02f;
  for (int i = 0; i < w_ * h_; ++i) {
    G *g = &g_[size_t(i) * 3];
    const float x = im.d[size_t(i)];
    int hit = -1;
    for (int k = 0; k < 3 && hit < 0; ++k)
      if (g[k].w > 0 && (x - g[k].m) * (x - g[k].m) < float(k_ * k_) * g[k].v) hit = k;
    for (int k = 0; k < 3; ++k) g[k].w *= 1 - a;
    if (hit < 0) {
      hit = 2;
      g[2] = {a, x, v0};
    } else {
      G &q = g[hit];
      q.w += a;
      const float r = std::min(1.0f, a / q.w), d = x - q.m;
      q.m += r * d;
      q.v = std::max(1e-5f, q.v + r * (d * d - q.v));
    }
    float s = g[0].w + g[1].w + g[2].w;
    for (int k = 0; k < 3; ++k) g[k].w /= s;
    const G matched = g[hit];
    std::sort(g, g + 3, [](const G &p, const G &q) { return p.w / std::sqrt(p.v + 1e-9f) > q.w / std::sqrt(q.v + 1e-9f); });
    float cum = 0;
    bool bg = false;
    for (int k = 0; k < 3 && cum < 0.75f; ++k) {  // the components that carry most of the weight are background
      bg = bg || (g[k].m == matched.m && g[k].w == matched.w);
      cum += g[k].w;
    }
    out.d[size_t(i)] = bg ? 0 : 255;
  }
  return out;
}

std::vector<int> hungarian(const MatX &c, double forbid) {
  // Shortest augmenting paths with potentials, O(n^2 m). Forbidden entries get a cost above any legal total.
  const int n = c.r, m = std::max(c.c, 1) + n;  // n dummy columns let a row stay unassigned
  double big = 1;
  for (double v : c.a)
    if (v < forbid) big += std::abs(v);
  const double none = 4 * big, never = 64 * big;
  auto cost = [&](int i, int j) {
    if (j >= c.c) return none;
    return c(i, j) < forbid ? c(i, j) : never;
  };
  std::vector<double> u(size_t(n + 1), 0.0), v(size_t(m + 1), 0.0);
  std::vector<int> p(size_t(m + 1), 0), way(size_t(m + 1), 0);
  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv(size_t(m + 1), std::numeric_limits<double>::infinity());
    std::vector<char> used(size_t(m + 1), 0);
    do {
      used[size_t(j0)] = 1;
      const int i0 = p[size_t(j0)];
      int j1 = 0;
      double delta = std::numeric_limits<double>::infinity();
      for (int j = 1; j <= m; ++j) {
        if (used[size_t(j)]) continue;
        const double cur = cost(i0 - 1, j - 1) - u[size_t(i0)] - v[size_t(j)];
        if (cur < minv[size_t(j)]) {
          minv[size_t(j)] = cur;
          way[size_t(j)] = j0;
        }
        if (minv[size_t(j)] < delta) {
          delta = minv[size_t(j)];
          j1 = j;
        }
      }
      for (int j = 0; j <= m; ++j) {
        if (used[size_t(j)]) {
          u[size_t(p[size_t(j)])] += delta;
          v[size_t(j)] -= delta;
        } else {
          minv[size_t(j)] -= delta;
        }
      }
      j0 = j1;
    } while (p[size_t(j0)]);
    do {
      const int j1 = way[size_t(j0)];
      p[size_t(j0)] = p[size_t(j1)];
      j0 = j1;
    } while (j0);
  }
  std::vector<int> out(size_t(n), -1);
  for (int j = 1; j <= c.c; ++j)
    if (p[size_t(j)] && c(p[size_t(j)] - 1, j - 1) < forbid) out[size_t(p[size_t(j)] - 1)] = j - 1;
  return out;
}

void Kalman::init(const Vec2 &z, double pv, double vv) {
  x = {};
  P = {};
  x[0] = z[0];
  x[1] = z[1];
  P(0, 0) = P(1, 1) = pv;
  P(2, 2) = P(3, 3) = vv;
}
void Kalman::predict(double q) {
  Mat<4, 4> F = Mat<4, 4>::identity();
  F(0, 2) = F(1, 3) = 1;
  x = F * x;
  P = F * P * F.t();
  for (int k = 0; k < 2; ++k) {  // white acceleration over one frame
    P(k, k) += q / 3;
    P(k, k + 2) += q / 2;
    P(k + 2, k) += q / 2;
    P(k + 2, k + 2) += q;
  }
}
namespace {
Mat<2, 2> innovationInverse(const Mat<4, 4> &P, double r) {
  const double a = P(0, 0) + r, b = P(0, 1), d = P(1, 1) + r, dt = a * d - b * b;
  Mat<2, 2> S;
  S(0, 0) = d / dt;
  S(0, 1) = S(1, 0) = -b / dt;
  S(1, 1) = a / dt;
  return S;
}
}  // namespace
double Kalman::mahalanobis2(const Vec2 &z, double r) const {
  const Vec2 e = z - vec2(x[0], x[1]);
  return e.dot(innovationInverse(P, r) * e);
}
void Kalman::update(const Vec2 &z, double r) {
  Mat<4, 2> PH;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 2; ++j) PH(i, j) = P(i, j);
  const Mat<4, 2> K = PH * innovationInverse(P, r);
  x += K * (z - vec2(x[0], x[1]));
  Mat<4, 4> I = Mat<4, 4>::identity();
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 2; ++j) I(i, j) -= K(i, j);
  P = I * P * I.t() + K * K.t() * r;
}

void Tracker::step(const std::vector<Vec2> &det) {
  for (Track &t : tracks) {
    t.kf.predict(processVar);
    ++t.age;
  }
  MatX C(int(tracks.size()), int(det.size()));
  for (int i = 0; i < C.r; ++i)
    for (int j = 0; j < C.c; ++j) {
      const double m = tracks[size_t(i)].kf.mahalanobis2(det[size_t(j)], measureVar);
      C(i, j) = m < gate ? m : 1e18;
    }
  const auto as = hungarian(C);
  std::vector<char> taken(det.size(), 0);
  for (size_t i = 0; i < tracks.size(); ++i) {
    if (as[i] >= 0) {
      tracks[i].kf.update(det[size_t(as[i])], measureVar);
      tracks[i].missed = 0;
      ++tracks[i].hits;
      taken[size_t(as[i])] = 1;
    } else {
      ++tracks[i].missed;
    }
  }
  std::erase_if(tracks, [&](const Track &t) { return t.missed > maxMissed || (t.hits < confirm && t.missed > 1); });
  for (size_t j = 0; j < det.size(); ++j)
    if (!taken[j]) {
      Track t;
      t.id = next_++;
      t.hits = 1;
      t.kf.init(det[j], measureVar, 25);
      tracks.push_back(t);
    }
}
}  // namespace plx
