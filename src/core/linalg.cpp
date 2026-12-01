#include "core/linalg.hpp"
#include <algorithm>
#include <numeric>

namespace plx {

double det(const Mat3 &m) {
  return m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1)) - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0)) +
         m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0));
}
Mat3 cofactor(const Mat3 &m) {
  Mat3 c;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      const int a = (i + 1) % 3, b = (i + 2) % 3, d = (j + 1) % 3, e = (j + 2) % 3;
      c(i, j) = m(a, d) * m(b, e) - m(a, e) * m(b, d);
    }
  return c;
}
Mat3 inverse(const Mat3 &m) { return cofactor(m).t() / det(m); }

MatX MatX::t() const {
  MatX m(c, r);
  for (int i = 0; i < r; ++i)
    for (int j = 0; j < c; ++j) m(j, i) = (*this)(i, j);
  return m;
}
MatX MatX::operator*(const MatX &o) const {
  MatX m(r, o.c);
  for (int i = 0; i < r; ++i)
    for (int k = 0; k < c; ++k) {
      const double v = (*this)(i, k);
      if (v == 0) continue;
      for (int j = 0; j < o.c; ++j) m(i, j) += v * o(k, j);
    }
  return m;
}
MatX MatX::identity(int n) {
  MatX m(n, n);
  for (int i = 0; i < n; ++i) m(i, i) = 1;
  return m;
}

namespace {
// Householder QR of a (m >= n): R in the upper triangle, reflectors applied to q (m x m) when given.
void householder(MatX &a, MatX *q, VecX *b) {
  const int m = a.r, n = a.c;
  VecX v(size_t(m), 0.0);
  for (int k = 0; k < std::min(m - 1, n); ++k) {
    double s = 0;
    for (int i = k; i < m; ++i) s += a(i, k) * a(i, k);
    s = std::sqrt(s);
    if (s == 0) continue;
    if (a(k, k) > 0) s = -s;
    for (int i = k; i < m; ++i) v[i] = a(i, k);
    v[k] -= s;
    double vv = 0;
    for (int i = k; i < m; ++i) vv += v[i] * v[i];
    if (vv == 0) continue;
    for (int j = k; j < n; ++j) {
      double d = 0;
      for (int i = k; i < m; ++i) d += v[i] * a(i, j);
      d *= 2 / vv;
      for (int i = k; i < m; ++i) a(i, j) -= d * v[i];
    }
    if (b) {
      double d = 0;
      for (int i = k; i < m; ++i) d += v[i] * (*b)[i];
      d *= 2 / vv;
      for (int i = k; i < m; ++i) (*b)[i] -= d * v[i];
    }
    if (q)
      for (int j = 0; j < m; ++j) {  // q <- q H
        double d = 0;
        for (int i = k; i < m; ++i) d += (*q)(j, i) * v[i];
        d *= 2 / vv;
        for (int i = k; i < m; ++i) (*q)(j, i) -= d * v[i];
      }
  }
}

Svd svdTall(const MatX &a) {  // r >= c
  const int m = a.r, n = a.c;
  MatX u = a, v = MatX::identity(n);
  for (int sweep = 0; sweep < 60; ++sweep) {
    bool done = true;
    for (int p = 0; p < n; ++p)
      for (int q = p + 1; q < n; ++q) {
        double al = 0, be = 0, ga = 0;
        for (int i = 0; i < m; ++i) {
          al += u(i, p) * u(i, p);
          be += u(i, q) * u(i, q);
          ga += u(i, p) * u(i, q);
        }
        if (std::abs(ga) <= 1e-16 * std::sqrt(al * be) || ga == 0) continue;
        done = false;
        const double z = (be - al) / (2 * ga);
        const double t = (z >= 0 ? 1 : -1) / (std::abs(z) + std::sqrt(1 + z * z));
        const double c = 1 / std::sqrt(1 + t * t), s = c * t;
        for (int i = 0; i < m; ++i) {
          const double x = u(i, p), y = u(i, q);
          u(i, p) = c * x - s * y;
          u(i, q) = s * x + c * y;
        }
        for (int i = 0; i < n; ++i) {
          const double x = v(i, p), y = v(i, q);
          v(i, p) = c * x - s * y;
          v(i, q) = s * x + c * y;
        }
      }
    if (done) break;
  }
  VecX s(size_t(n), 0.0);
  for (int j = 0; j < n; ++j) {
    double q = 0;
    for (int i = 0; i < m; ++i) q += u(i, j) * u(i, j);
    s[j] = std::sqrt(q);
  }
  std::vector<int> ord(size_t(n), 0);
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return s[x] > s[y]; });
  Svd out{MatX(m, n), VecX(size_t(n), 0.0), MatX(n, n)};
  const double top = s[ord[0]];
  for (int k = 0; k < n; ++k) {
    const int j = ord[k];
    out.s[k] = s[j];
    for (int i = 0; i < n; ++i) out.v(i, k) = v(i, j);
    if (s[j] > 1e-300 && s[j] > 1e-15 * top) {
      for (int i = 0; i < m; ++i) out.u(i, k) = u(i, j) / s[j];
    } else {  // complete the basis by Gram-Schmidt
      for (int e = 0; e < m; ++e) {
        VecX w(size_t(m), 0.0);
        w[e] = 1;
        for (int pass = 0; pass < 2; ++pass)
          for (int l = 0; l < k; ++l) {
            double d = 0;
            for (int i = 0; i < m; ++i) d += w[i] * out.u(i, l);
            for (int i = 0; i < m; ++i) w[i] -= d * out.u(i, l);
          }
        double q = 0;
        for (double x : w) q += x * x;
        if (q > 0.5 / m) {
          for (int i = 0; i < m; ++i) out.u(i, k) = w[i] / std::sqrt(q);
          break;
        }
      }
    }
  }
  return out;
}
}  // namespace

Svd svd(const MatX &a) {
  if (a.r >= a.c) {
    if (a.r > 2 * a.c) {  // reduce to R first
      MatX r = a, q = a.r <= 64 ? MatX::identity(a.r) : MatX();
      householder(r, a.r <= 64 ? &q : nullptr, nullptr);
      MatX sq(a.c, a.c);
      for (int i = 0; i < a.c; ++i)
        for (int j = i; j < a.c; ++j) sq(i, j) = r(i, j);
      Svd s = svdTall(sq);
      if (a.r <= 64) {
        MatX u(a.r, a.c);
        for (int i = 0; i < a.r; ++i)
          for (int k = 0; k < a.c; ++k)
            for (int j = 0; j < a.c; ++j) u(i, j) += q(i, k) * s.u(k, j);
        s.u = u;
      } else {
        MatX u = a * s.v;
        for (int j = 0; j < a.c; ++j)
          for (int i = 0; i < a.r; ++i) u(i, j) = s.s[j] > 0 ? u(i, j) / s.s[j] : 0;
        s.u = u;
      }
      return s;
    }
    return svdTall(a);
  }
  Svd s = svd(a.t());
  std::swap(s.u, s.v);
  return s;
}

Svd3 svd3(const Mat3 &m) {
  MatX a(3, 3);
  for (int i = 0; i < 9; ++i) a.a[i] = m.a[i];
  const Svd s = svdTall(a);
  Svd3 o;
  for (int i = 0; i < 9; ++i) {
    o.u.a[i] = s.u.a[i];
    o.v.a[i] = s.v.a[i];
  }
  for (int i = 0; i < 3; ++i) o.s[i] = s.s[i];
  return o;
}

void symEig(const MatX &in, VecX &w, MatX &v) {
  const int n = in.r;
  MatX a = in;
  MatX q = MatX::identity(n);
  for (int sweep = 0; sweep < 80; ++sweep) {
    double off = 0, dg = 0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) (i == j ? dg : off) += a(i, j) * a(i, j);
    if (off <= 1e-32 * dg || off == 0) break;
    for (int p = 0; p < n; ++p)
      for (int r = p + 1; r < n; ++r) {
        if (a(p, r) == 0) continue;
        const double th = (a(r, r) - a(p, p)) / (2 * a(p, r));
        const double t = (th >= 0 ? 1 : -1) / (std::abs(th) + std::sqrt(th * th + 1));
        const double c = 1 / std::sqrt(t * t + 1), s = t * c;
        for (int k = 0; k < n; ++k) {
          const double x = a(k, p), y = a(k, r);
          a(k, p) = c * x - s * y;
          a(k, r) = s * x + c * y;
        }
        for (int k = 0; k < n; ++k) {
          const double x = a(p, k), y = a(r, k);
          a(p, k) = c * x - s * y;
          a(r, k) = s * x + c * y;
        }
        for (int k = 0; k < n; ++k) {
          const double x = q(k, p), y = q(k, r);
          q(k, p) = c * x - s * y;
          q(k, r) = s * x + c * y;
        }
      }
  }
  std::vector<int> ord(size_t(n), 0);
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return a(x, x) < a(y, y); });
  w.assign(size_t(n), 0.0);
  v = MatX(n, n);
  for (int k = 0; k < n; ++k) {
    w[k] = a(ord[k], ord[k]);
    for (int i = 0; i < n; ++i) v(i, k) = q(i, ord[k]);
  }
}

bool solveLU(MatX a, VecX b, VecX &x) {
  const int n = a.r;
  for (int k = 0; k < n; ++k) {
    int p = k;
    for (int i = k + 1; i < n; ++i)
      if (std::abs(a(i, k)) > std::abs(a(p, k))) p = i;
    if (!(std::abs(a(p, k)) > 1e-300)) return false;
    if (p != k) {
      for (int j = 0; j < n; ++j) std::swap(a(k, j), a(p, j));
      std::swap(b[k], b[p]);
    }
    for (int i = k + 1; i < n; ++i) {
      const double f = a(i, k) / a(k, k);
      if (f == 0) continue;
      for (int j = k; j < n; ++j) a(i, j) -= f * a(k, j);
      b[i] -= f * b[k];
    }
  }
  x.assign(size_t(n), 0.0);
  for (int i = n - 1; i >= 0; --i) {
    double s = b[i];
    for (int j = i + 1; j < n; ++j) s -= a(i, j) * x[j];
    x[i] = s / a(i, i);
  }
  return true;
}

bool choleskyFactor(MatX &a) {
  const int n = a.r;
  for (int j = 0; j < n; ++j) {
    double d = a(j, j);
    for (int k = 0; k < j; ++k) d -= a(j, k) * a(j, k);
    if (!(d > 0)) return false;
    d = std::sqrt(d);
    a(j, j) = d;
    for (int i = j + 1; i < n; ++i) {
      double s = a(i, j);
      for (int k = 0; k < j; ++k) s -= a(i, k) * a(j, k);
      a(i, j) = s / d;
    }
  }
  return true;
}
bool solveCholesky(const MatX &in, const VecX &b, VecX &x) {
  MatX a = in;
  if (!choleskyFactor(a)) return false;
  const int n = a.r;
  x = b;
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < i; ++k) x[i] -= a(i, k) * x[k];
    x[i] /= a(i, i);
  }
  for (int i = n - 1; i >= 0; --i) {
    for (int k = i + 1; k < n; ++k) x[i] -= a(k, i) * x[k];
    x[i] /= a(i, i);
  }
  return true;
}
MatX inverseSpd(const MatX &a) {
  MatX l = a;
  if (!choleskyFactor(l)) return MatX();
  const int n = a.r;
  MatX inv(n, n);
  for (int j = 0; j < n; ++j) {
    VecX x(size_t(n), 0.0);
    x[j] = 1;
    for (int i = j; i < n; ++i) {
      for (int k = j; k < i; ++k) x[i] -= l(i, k) * x[k];
      x[i] /= l(i, i);
    }
    for (int i = n - 1; i >= 0; --i) {
      for (int k = i + 1; k < n; ++k) x[i] -= l(k, i) * x[k];
      x[i] /= l(i, i);
    }
    for (int i = 0; i < n; ++i) inv(i, j) = x[i];
  }
  return inv;
}

VecX lstsq(const MatX &in, const VecX &rhs) {
  MatX a = in;
  VecX b = rhs;
  householder(a, nullptr, &b);
  const int n = a.c;
  VecX x(size_t(n), 0.0);
  for (int i = n - 1; i >= 0; --i) {
    double s = b[i];
    for (int j = i + 1; j < n; ++j) s -= a(i, j) * x[j];
    x[i] = std::abs(a(i, i)) > 1e-300 ? s / a(i, i) : 0;
  }
  return x;
}

MatX nullspaceRows(const MatX &a) {
  MatX at = a.t(), q = MatX::identity(a.c);
  householder(at, &q, nullptr);
  MatX n(a.c - a.r, a.c);
  for (int i = 0; i < n.r; ++i)
    for (int j = 0; j < a.c; ++j) n(i, j) = q(j, a.r + i);
  return n;
}
VecX nullVector(const MatX &a) {
  if (a.r < a.c) {
    const MatX n = nullspaceRows(a);
    return VecX(n.a.begin(), n.a.begin() + a.c);
  }
  const Svd s = svd(a);
  VecX v(size_t(a.c), 0.0);
  for (int i = 0; i < a.c; ++i) v[i] = s.v(i, a.c - 1);
  return v;
}
Mat3 nearestRotation(const Mat3 &m) {
  const Svd3 s = svd3(m);
  const double d = det(s.u) * det(s.v) < 0 ? -1 : 1;
  return s.u * diag3(1, 1, d) * s.v.t();
}

double polyEval(const VecX &p, double x) {
  double s = 0;
  for (size_t i = p.size(); i-- > 0;) s = s * x + p[i];
  return s;
}
namespace {
VecX derivative(const VecX &p) {
  VecX d(p.size() > 1 ? p.size() - 1 : 1, 0.0);
  for (size_t i = 1; i < p.size(); ++i) d[i - 1] = p[i] * double(i);
  return d;
}
void trim(VecX &p) {
  double m = 0;
  for (double v : p) m = std::max(m, std::abs(v));
  while (p.size() > 1 && std::abs(p.back()) <= 1e-14 * m) p.pop_back();
}
void normalise(VecX &p) {
  double m = 0;
  for (double v : p) m = std::max(m, std::abs(v));
  if (m > 0)
    for (double &v : p) v /= m;
}
std::vector<VecX> sturmChain(VecX p) {
  normalise(p);
  std::vector<VecX> c{p, derivative(p)};
  normalise(c[1]);
  while (c.back().size() > 1) {
    VecX r = c[c.size() - 2];
    const VecX &d = c.back();
    while (r.size() >= d.size()) {
      const double f = r.back() / d.back();
      for (size_t i = 0; i < d.size(); ++i) r[r.size() - d.size() + i] -= f * d[i];
      r.pop_back();
    }
    for (double &v : r) v = -v;
    double m = 0;
    for (double v : r) m = std::max(m, std::abs(v));
    if (m < 1e-13) break;  // p and p' share a factor: repeated roots
    while (r.size() > 1 && std::abs(r.back()) < 1e-14 * m) r.pop_back();
    normalise(r);
    c.push_back(r);
  }
  return c;
}
int signChanges(const std::vector<VecX> &c, double x) {
  int n = 0, last = 0;
  for (const VecX &p : c) {
    const double v = polyEval(p, x);
    const int s = v > 0 ? 1 : v < 0 ? -1 : 0;
    if (s && last && s != last) ++n;
    if (s) last = s;
  }
  return n;
}
double bound(const VecX &p) {  // Cauchy
  double m = 0;
  for (size_t i = 0; i + 1 < p.size(); ++i) m = std::max(m, std::abs(p[i] / p.back()));
  return 1 + m;
}
double bisect(const VecX &p, double lo, double hi) {
  double flo = polyEval(p, lo);
  for (int i = 0; i < 200; ++i) {
    const double mid = 0.5 * (lo + hi);
    if (mid == lo || mid == hi) break;
    const double f = polyEval(p, mid);
    if (f == 0) return mid;
    if ((f > 0) == (flo > 0)) {
      lo = mid;
      flo = f;
    } else {
      hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}
}  // namespace

int sturmCount(const VecX &p, double lo, double hi) {
  const auto c = sturmChain(p);
  return signChanges(c, lo) - signChanges(c, hi);
}

std::vector<double> realRootsSturm(VecX p, double tol) {
  trim(p);
  std::vector<double> out;
  if (p.size() < 2) return out;
  const auto chain = sturmChain(p);
  struct Iv { double lo, hi; int nl, nh; };
  const double b = bound(p);
  std::vector<Iv> st{{-b, b, signChanges(chain, -b), signChanges(chain, b)}};
  while (!st.empty()) {
    const Iv v = st.back();
    st.pop_back();
    const int n = v.nl - v.nh;
    if (n <= 0) continue;
    const double flo = polyEval(p, v.lo), fhi = polyEval(p, v.hi);
    if (n == 1 && (flo > 0) != (fhi > 0)) {
      out.push_back(bisect(p, v.lo, v.hi));
      continue;
    }
    const double mid = 0.5 * (v.lo + v.hi);
    if (v.hi - v.lo < tol * std::max(1.0, std::abs(mid)) || mid == v.lo || mid == v.hi) {
      out.push_back(mid);
      continue;
    }
    const int nm = signChanges(chain, mid);
    st.push_back({mid, v.hi, nm, v.nh});
    st.push_back({v.lo, mid, v.nl, nm});
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<double> realRootsInterlace(VecX p) {
  trim(p);
  if (p.size() < 2) return {};
  if (p.size() == 2) return {-p[0] / p[1]};
  std::vector<double> crit = realRootsInterlace(derivative(p));
  const double b = bound(p);
  crit.insert(crit.begin(), -b);
  crit.push_back(b);
  std::vector<double> out;
  for (size_t i = 0; i + 1 < crit.size(); ++i) {
    const double lo = crit[i], hi = crit[i + 1];
    if (!(hi > lo)) continue;
    const double fl = polyEval(p, lo), fh = polyEval(p, hi);
    double scale = 0, pw = 1;  // rounding level of p at hi, used to accept a double root
    for (double v : p) {
      scale += std::abs(v) * pw;
      pw *= std::abs(hi);
    }
    if (fl != 0 && fh != 0 && (fl > 0) != (fh > 0)) {
      out.push_back(bisect(p, lo, hi));
    } else if (i + 2 < crit.size() && std::abs(fh) < 4e-15 * scale) {
      out.push_back(hi);
    }
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

}  // namespace plx
