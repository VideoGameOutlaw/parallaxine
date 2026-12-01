// Rotation averaging and SE(3) pose graphs.
#include "sfm/sfm.hpp"
#include <algorithm>

namespace plx {

std::vector<Mat3> averageRotations(int n, const std::vector<RelRot> &edges, int iterations) {
  std::vector<Mat3> R(size_t(n), Mat3::identity());
  std::vector<char> seen(size_t(n), 0);
  seen[0] = 1;
  for (bool grew = true; grew;) {  // breadth-first tree for the start
    grew = false;
    for (const RelRot &e : edges) {
      if (seen[size_t(e.i)] && !seen[size_t(e.j)]) {
        R[size_t(e.j)] = e.R * R[size_t(e.i)];
        seen[size_t(e.j)] = 1;
        grew = true;
      } else if (seen[size_t(e.j)] && !seen[size_t(e.i)]) {
        R[size_t(e.i)] = e.R.t() * R[size_t(e.j)];
        seen[size_t(e.i)] = 1;
        grew = true;
      }
    }
  }
  if (n < 2) return R;
  // Iteratively reweighted least squares in the Lie algebra, node 0 held. The first passes use an L1 weight,
  // the later ones Geman-McClure, which ignores wrong edges.
  for (int it = 0; it < iterations; ++it) {
    MatX A(n - 1, n - 1);
    std::vector<VecX> b(3, VecX(size_t(n - 1), 0.0));
    for (const RelRot &e : edges) {
      const Vec3 w = logSO3(R[size_t(e.j)].t() * e.R * R[size_t(e.i)]);  // body-frame update: R_j <- R_j exp(d_j)
      const double s = w.norm();
      const double wt = it < iterations / 2 ? 1 / std::max(s, 1e-4) : 1 / ((0.0025 + s * s) * (0.0025 + s * s));
      const int i = e.i - 1, j = e.j - 1;
      // d_j - d_i = w for small updates; R_j^T E R_i is close to the identity
      if (i >= 0) A(i, i) += wt;
      if (j >= 0) A(j, j) += wt;
      if (i >= 0 && j >= 0) {
        A(i, j) -= wt;
        A(j, i) -= wt;
      }
      for (int k = 0; k < 3; ++k) {
        if (i >= 0) b[size_t(k)][size_t(i)] -= wt * w[k];
        if (j >= 0) b[size_t(k)][size_t(j)] += wt * w[k];
      }
    }
    VecX d[3];
    for (int k = 0; k < 3; ++k)
      if (!solveCholesky(A, b[size_t(k)], d[k])) return R;
    double mx = 0;
    for (int i = 1; i < n; ++i) {
      const Vec3 w = vec3(d[0][size_t(i - 1)], d[1][size_t(i - 1)], d[2][size_t(i - 1)]);
      R[size_t(i)] = R[size_t(i)] * expSO3(w);
      mx = std::max(mx, w.norm());
    }
    if (mx < 1e-12 && it > iterations / 2) break;
  }
  return R;
}

namespace {
Mat<6, 1> edgeResidual(const Pose &a, const Pose &b, const PoseEdge &e) {
  const Pose d = e.E * a * b.inverse();  // identity when b = E a
  const Vec3 w = logSO3(d.R);
  Mat<6, 1> r;
  for (int k = 0; k < 3; ++k) {
    r[k] = w[k];
    r[3 + k] = d.t[k];
  }
  return r;
}
Pose perturb(const Pose &p, int k, double h) {
  Vec3 w, t;
  (k < 3 ? w[k] : t[k - 3]) = h;
  return {expSO3(w) * p.R, p.t + t};
}
}  // namespace

double optimisePoseGraph(std::vector<Pose> &poses, const std::vector<PoseEdge> &edges, int iterations) {
  const int n = int(poses.size()), m = 6 * (n - 1);
  auto cost = [&](const std::vector<Pose> &p) {
    double s = 0;
    for (const PoseEdge &e : edges) {
      const auto r = edgeResidual(p[size_t(e.i)], p[size_t(e.j)], e);
      s += e.weight * r.dot(r);
    }
    return s;
  };
  double c = cost(poses), lam = 1e-6;
  for (int it = 0; it < iterations; ++it) {
    MatX A(m, m);
    VecX g(size_t(m), 0.0);
    for (const PoseEdge &e : edges) {
      const auto r = edgeResidual(poses[size_t(e.i)], poses[size_t(e.j)], e);
      double J[6][12];
      for (int k = 0; k < 6; ++k) {  // central differences; the residual is smooth and cheap
        const double h = 1e-6;
        const auto ip = edgeResidual(perturb(poses[size_t(e.i)], k, h), poses[size_t(e.j)], e);
        const auto im = edgeResidual(perturb(poses[size_t(e.i)], k, -h), poses[size_t(e.j)], e);
        const auto jp = edgeResidual(poses[size_t(e.i)], perturb(poses[size_t(e.j)], k, h), e);
        const auto jm = edgeResidual(poses[size_t(e.i)], perturb(poses[size_t(e.j)], k, -h), e);
        for (int q = 0; q < 6; ++q) {
          J[q][k] = (ip[q] - im[q]) / (2 * h);
          J[q][6 + k] = (jp[q] - jm[q]) / (2 * h);
        }
      }
      auto var = [&](int k) { return k < 6 ? 6 * (e.i - 1) + k : 6 * (e.j - 1) + k - 6; };
      for (int a = 0; a < 12; ++a) {
        if (var(a) < 0 || (a < 6 && e.i == 0) || (a >= 6 && e.j == 0)) continue;
        for (int q = 0; q < 6; ++q) g[size_t(var(a))] -= e.weight * J[q][a] * r[q];
        for (int b = 0; b < 12; ++b) {
          if ((b < 6 && e.i == 0) || (b >= 6 && e.j == 0)) continue;
          for (int q = 0; q < 6; ++q) A(var(a), var(b)) += e.weight * J[q][a] * J[q][b];
        }
      }
    }
    for (int k = 0; k < m; ++k) A(k, k) *= 1 + lam;
    VecX d;
    if (!solveCholesky(A, g, d)) break;
    auto np = poses;
    for (int i = 1; i < n; ++i) {
      const double *q = &d[size_t(6 * (i - 1))];
      np[size_t(i)] = {expSO3(vec3(q[0], q[1], q[2])) * poses[size_t(i)].R, poses[size_t(i)].t + vec3(q[3], q[4], q[5])};
    }
    const double nc = cost(np);
    if (nc < c) {
      const bool done = c - nc < 1e-10 * c;
      poses = np;
      c = nc;
      lam = std::max(1e-12, lam * 0.2);
      if (done) break;
    } else {
      lam = std::max(1e-6, lam * 10);
      if (lam > 1e6) break;
    }
  }
  return c;
}
}  // namespace plx
