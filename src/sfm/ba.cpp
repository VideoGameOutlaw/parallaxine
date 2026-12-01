// Levenberg-Marquardt bundle adjustment. Points are eliminated with the Schur complement; the reduced
// camera system is kept in a row envelope (skyline) and factored there.
#include "sfm/sfm.hpp"
#include <algorithm>

namespace plx {

double lossRho(Loss l, double c, double s) {
  const double c2 = c * c;
  switch (l) {
    case Loss::huber: return s <= c2 ? s : 2 * c * std::sqrt(s) - c2;
    case Loss::cauchy: return c2 * std::log1p(s / c2);
    case Loss::tukey: {
      if (s >= c2) return c2 / 3;
      const double u = 1 - s / c2;
      return c2 / 3 * (1 - u * u * u);
    }
    default: return s;
  }
}
double lossWeight(Loss l, double c, double s) {
  const double c2 = c * c;
  switch (l) {
    case Loss::huber: return s <= c2 ? 1 : c / std::sqrt(s);
    case Loss::cauchy: return 1 / (1 + s / c2);
    case Loss::tukey: return s >= c2 ? 0 : (1 - s / c2) * (1 - s / c2);
    default: return 1;
  }
}

Vec2 reprojection(const Camera &c, const Pose &p, const Vec3 &X, const Vec2 &px, Mat<2, 6> *jc, Mat<2, 3> *jx, Mat<2, 9> *ji) {
  const Vec3 rx = p.R * X;
  if (!jc) return c.project(rx + p.t) - px;
  Mat<2, 3> j;
  Mat<2, 9> jp;
  const Vec2 r = c.projectJ(rx + p.t, j, jp) - px;
  const Mat<2, 3> jr = -(j * skew(rx));
  for (int e = 0; e < 2; ++e)
    for (int k = 0; k < 3; ++k) {
      (*jc)(e, k) = jr(e, k);
      (*jc)(e, 3 + k) = j(e, k);
    }
  *jx = j * p.R;
  if (ji) *ji = jp;
  return r;
}

namespace {
bool behind(const Camera &c, const Vec3 &q) { return c.lens != Lens::fisheye && q[2] <= 1e-9; }

// Row-envelope symmetric matrix: row i stores columns first[i]..i.
struct Skyline {
  int n = 0;
  std::vector<int> first;
  std::vector<size_t> off;
  std::vector<double> v;
  void init(std::vector<int> f) {
    first = std::move(f);
    n = int(first.size());
    off.assign(size_t(n) + 1, 0);
    for (int i = 0; i < n; ++i) off[size_t(i) + 1] = off[size_t(i)] + size_t(i - first[size_t(i)] + 1);
    v.assign(off[size_t(n)], 0.0);
  }
  double &at(int i, int j) { return v[off[size_t(i)] + size_t(j - first[size_t(i)])]; }
  bool factor() {
    for (int i = 0; i < n; ++i)
      for (int j = first[size_t(i)]; j <= i; ++j) {
        double s = at(i, j);
        const int k0 = std::max(first[size_t(i)], first[size_t(j)]);
        const double *a = &at(i, k0), *b = &at(j, k0);
        for (int k = 0; k < j - k0; ++k) s -= a[k] * b[k];
        if (i == j) {
          if (!(s > 0)) return false;
          at(i, i) = std::sqrt(s);
        } else {
          at(i, j) = s / at(j, j);
        }
      }
    return true;
  }
  void solve(VecX &x) {
    for (int i = 0; i < n; ++i) {
      for (int k = first[size_t(i)]; k < i; ++k) x[size_t(i)] -= at(i, k) * x[size_t(k)];
      x[size_t(i)] /= at(i, i);
    }
    for (int i = n - 1; i >= 0; --i) {
      x[size_t(i)] /= at(i, i);
      for (int k = first[size_t(i)]; k < i; ++k) x[size_t(k)] -= at(i, k) * x[size_t(i)];
    }
  }
};

struct Layout {
  int nv = 0, poseVars = 0, total = 0;
  std::vector<int> poseVar;             // first variable of each view, -1 when held
  std::vector<int> intr;                // optimised intrinsic indices
  std::vector<std::vector<int>> views;  // per point: observation ids
  int heldRow = -1;                     // variable removed to fix the scale
  int intrVar(int cam, int k) const { return poseVars + cam * int(intr.size()) + k; }
};
Layout makeLayout(const BaProblem &p, const BaOptions &o) {
  Layout l;
  l.nv = int(p.poses.size());
  l.poseVar.assign(size_t(l.nv), -1);
  int at = 0;
  for (int i = 0; i < l.nv; ++i) {
    if (o.gauge == Gauge::fixed && i == 0) continue;
    l.poseVar[size_t(i)] = at;
    at += 6;
  }
  l.poseVars = at;
  if (o.gauge == Gauge::fixed && l.nv > 1 && !o.fixStructure) {
    const Vec3 b = p.poses[1] * p.poses[0].centre();  // how scaling about camera 0 moves pose 1
    int k = 0;
    for (int i = 1; i < 3; ++i)
      if (std::abs(b[i]) > std::abs(b[k])) k = i;
    l.heldRow = l.poseVar[1] + 3 + k;
  }
  for (int k = 0; k < 9; ++k)
    if (o.intrinsicsMask >> k & 1) l.intr.push_back(k);
  l.total = l.poseVars + int(l.intr.size() * p.cams.size());
  l.views.assign(p.points.size(), {});
  for (size_t i = 0; i < p.obs.size(); ++i) l.views[size_t(p.obs[i].point)].push_back(int(i));
  return l;
}
std::vector<int> envelope(const BaProblem &p, const Layout &l) {
  std::vector<int> f(size_t(l.total), 0);
  for (int i = 0; i < l.total; ++i) f[size_t(i)] = i < l.poseVars ? i - (i % 6) : 0;
  for (const auto &v : l.views) {
    int lo = l.poseVars;
    for (int id : v) {
      const int pv = l.poseVar[size_t(p.obs[size_t(id)].view)];
      if (pv >= 0) lo = std::min(lo, pv);
    }
    for (int id : v) {
      const int pv = l.poseVar[size_t(p.obs[size_t(id)].view)];
      for (int k = 0; k < 6 && pv >= 0; ++k) f[size_t(pv + k)] = std::min(f[size_t(pv + k)], lo);
    }
  }
  return f;
}
struct Linear {
  Skyline S;                       // reduced system without damping of the camera block
  VecX b;
  std::vector<Mat3> Vinv;
  std::vector<Vec3> gp;
  struct Cross { int var, size; double w[9][3]; };
  std::vector<std::vector<Cross>> W;  // per point
  std::vector<double> diag;        // camera-block diagonal before the Schur update
};
// Assembles the reduced system; lam damps the point and camera diagonals.
bool assemble(const BaProblem &p, const BaOptions &o, const Layout &l, double lam, Linear &L) {
  L.S.init(envelope(p, l));
  L.b.assign(size_t(l.total), 0.0);
  L.diag.assign(size_t(l.total), 0.0);
  L.Vinv.assign(p.points.size(), Mat3{});
  L.gp.assign(p.points.size(), Vec3{});
  L.W.assign(p.points.size(), {});
  const int ni = int(l.intr.size());
  for (size_t pt = 0; pt < p.points.size(); ++pt) {
    Mat3 V;
    Vec3 g;
    auto &W = L.W[pt];
    auto block = [&](int var, int size) -> Linear::Cross & {
      for (auto &c : W)
        if (c.var == var) return c;
      W.push_back({});
      W.back().var = var;
      W.back().size = size;
      for (auto &r : W.back().w)
        for (double &x : r) x = 0;
      return W.back();
    };
    for (int id : l.views[pt]) {
      const BaObs &ob = p.obs[size_t(id)];
      const int cam = p.camOf[size_t(ob.view)];
      Mat<2, 6> jc;
      Mat<2, 3> jx;
      Mat<2, 9> ji;
      const Vec2 r = reprojection(p.cams[size_t(cam)], p.poses[size_t(ob.view)], p.points[pt], ob.px, &jc, &jx, &ji);
      const double w = lossWeight(o.loss, o.lossScale, r.dot(r));
      double J[2][15];
      int var[15], m = 0;
      const int pv = l.poseVar[size_t(ob.view)];
      for (int k = 0; k < 6 && pv >= 0; ++k, ++m) {
        var[m] = pv + k;
        for (int e = 0; e < 2; ++e) J[e][m] = pv + k == l.heldRow ? 0 : jc(e, k);
      }
      for (int k = 0; k < ni; ++k, ++m) {
        var[m] = l.intrVar(cam, k);
        for (int e = 0; e < 2; ++e) J[e][m] = ji(e, l.intr[size_t(k)]);
      }
      for (int a = 0; a < m; ++a) {
        L.b[size_t(var[a])] -= w * (J[0][a] * r[0] + J[1][a] * r[1]);
        for (int b = 0; b <= a; ++b)
          if (var[b] <= var[a]) L.S.at(var[a], var[b]) += w * (J[0][a] * J[0][b] + J[1][a] * J[1][b]);
      }
      if (o.fixStructure) continue;
      V += jx.t() * jx * w;
      g -= jx.t() * r * w;
      for (int part = 0; part < 2; ++part) {
        const int off = part ? (pv >= 0 ? 6 : 0) : 0, size = part ? ni : (pv >= 0 ? 6 : 0);
        if (!size) continue;
        auto &c = block(var[off], size);
        for (int a = 0; a < size; ++a)
          for (int k = 0; k < 3; ++k) c.w[a][k] += w * (J[0][off + a] * jx(0, k) + J[1][off + a] * jx(1, k));
      }
    }
    if (o.fixStructure) continue;
    for (int k = 0; k < 3; ++k) V(k, k) += lam * V(k, k) + 1e-12;
    const double dv = det(V);
    if (!(dv > 0)) {
      // a point with no weight left stays where it is
      W.clear();
      continue;
    }
    L.Vinv[pt] = inverse(V);
    L.gp[pt] = g;
  }
  for (int i = 0; i < l.total; ++i) {
    L.diag[size_t(i)] = L.S.at(i, i);
    L.S.at(i, i) += lam * std::max(L.S.at(i, i), 1e-9);
    if (i == l.heldRow || L.diag[size_t(i)] == 0) L.S.at(i, i) = 1;
  }
  for (size_t pt = 0; pt < p.points.size(); ++pt)
    for (auto &A : L.W[pt]) {
      double Y[9][3];
      for (int a = 0; a < A.size; ++a)
        for (int k = 0; k < 3; ++k) Y[a][k] = A.w[a][0] * L.Vinv[pt](0, k) + A.w[a][1] * L.Vinv[pt](1, k) + A.w[a][2] * L.Vinv[pt](2, k);
      for (int a = 0; a < A.size; ++a) L.b[size_t(A.var + a)] -= Y[a][0] * L.gp[pt][0] + Y[a][1] * L.gp[pt][1] + Y[a][2] * L.gp[pt][2];
      for (auto &B : L.W[pt]) {
        if (B.var > A.var) continue;
        for (int a = 0; a < A.size; ++a)
          for (int b = 0; b < B.size && B.var + b <= A.var + a; ++b)
            L.S.at(A.var + a, B.var + b) -= Y[a][0] * B.w[b][0] + Y[a][1] * B.w[b][1] + Y[a][2] * B.w[b][2];
      }
    }
  return true;
}
}  // namespace

double baCost(const BaProblem &p, const BaOptions &o) {
  double s = 0;
  for (const BaObs &ob : p.obs) {
    const Camera &c = p.cams[size_t(p.camOf[size_t(ob.view)])];
    const Vec3 q = p.poses[size_t(ob.view)] * p.points[size_t(ob.point)];
    if (behind(c, q)) return 1e300;
    const Vec2 r = c.project(q) - ob.px;
    s += lossRho(o.loss, o.lossScale, r.dot(r));
  }
  return std::isfinite(s) ? s : 1e300;
}

BaReport bundleAdjust(BaProblem &p, const BaOptions &o) {
  BaReport rep;
  const Layout l = makeLayout(p, o);
  double cost = baCost(p, o), lam = 1e-4;
  rep.initialCost = cost;
  rep.history.push_back(cost);
  rep.dense = l.total * (l.total + 1) / 2;
  for (int it = 0; it < o.maxIterations; ++it) {
    bool ok = false;
    double drop = 0;
    for (int tries = 0; tries < 10 && !ok; ++tries) {
      Linear L;
      assemble(p, o, l, lam, L);
      rep.envelope = int(L.S.v.size());
      if (L.S.factor()) {
        VecX d = L.b;
        if (l.heldRow >= 0) d[size_t(l.heldRow)] = 0;
        L.S.solve(d);
        BaProblem q = p;
        for (int i = 0; i < l.nv; ++i) {
          const int v = l.poseVar[size_t(i)];
          if (v < 0) continue;
          q.poses[size_t(i)].R = expSO3(vec3(d[size_t(v)], d[size_t(v + 1)], d[size_t(v + 2)])) * p.poses[size_t(i)].R;
          for (int k = 0; k < 3; ++k)
            if (v + 3 + k != l.heldRow) q.poses[size_t(i)].t[k] += d[size_t(v + 3 + k)];
        }
        for (size_t c = 0; c < p.cams.size() && !l.intr.empty(); ++c) {
          auto pr = p.cams[c].params();
          for (size_t k = 0; k < l.intr.size(); ++k) pr[size_t(l.intr[k])] += d[size_t(l.intrVar(int(c), int(k)))];
          q.cams[c].setParams(pr);
        }
        if (!o.fixStructure)
          for (size_t pt = 0; pt < p.points.size(); ++pt) {
            Vec3 g = L.gp[pt];
            for (auto &W : L.W[pt])
              for (int a = 0; a < W.size; ++a)
                for (int k = 0; k < 3; ++k) g[k] -= W.w[a][k] * (W.var + a == l.heldRow ? 0 : d[size_t(W.var + a)]);
            q.points[pt] += L.Vinv[pt] * g;
          }
        const double c = baCost(q, o);
        if (c < cost) {
          ok = true;
          drop = (cost - c) / std::max(cost, 1e-300);
          p = std::move(q);
          cost = c;
          lam = std::max(1e-14, lam * 0.15);
        }
      }
      if (!ok) lam *= 8;
    }
    if (!ok) {
      rep.converged = true;  // no damping lowers the cost: a stationary point to working precision
      break;
    }
    ++rep.iterations;
    rep.history.push_back(cost);
    if (drop < o.relTol) {
      rep.converged = true;
      break;
    }
  }
  rep.finalCost = cost;
  return rep;
}

MatX poseCovariance(const BaProblem &p, const BaOptions &o) {
  const Layout l = makeLayout(p, o);
  Linear L;
  assemble(p, o, l, 0, L);
  MatX S(l.total, l.total);
  for (int i = 0; i < l.total; ++i)
    for (int j = L.S.first[size_t(i)]; j <= i; ++j) S(i, j) = S(j, i) = L.S.at(i, j);
  MatX inv;
  if (o.gauge == Gauge::free) {  // pseudo-inverse: the seven gauge directions carry no information
    VecX w;
    MatX v;
    symEig(S, w, v);
    inv = MatX(l.total, l.total);
    for (int k = 7; k < l.total; ++k)
      for (int i = 0; i < l.total; ++i)
        for (int j = 0; j < l.total; ++j) inv(i, j) += v(i, k) * v(j, k) / w[size_t(k)];
  } else {
    inv = inverseSpd(S);
  }
  if (l.heldRow >= 0 && inv.r) inv(l.heldRow, l.heldRow) = 0;
  return inv;
}
}  // namespace plx
