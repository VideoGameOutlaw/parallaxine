// Forward-mode dual numbers with N partials. Used as the reference for every analytic Jacobian.
#pragma once
#include <cmath>

namespace plx {
template <int N> struct Dual {
  double v = 0, d[N] = {};
  Dual() = default;
  Dual(double x) : v(x) {}
  static Dual var(double x, int i) { Dual r(x); r.d[i] = 1; return r; }
  explicit operator double() const { return v; }
};
template <int N> Dual<N> chain(const Dual<N> &a, double f, double df) {
  Dual<N> r(f);
  for (int i = 0; i < N; ++i) r.d[i] = df * a.d[i];
  return r;
}
#define PLX_DUAL_BIN(op, value, deriv)                                                  \
  template <int N> Dual<N> operator op(const Dual<N> &a, const Dual<N> &b) {            \
    Dual<N> r(value);                                                                   \
    for (int i = 0; i < N; ++i) r.d[i] = deriv;                                         \
    return r;                                                                           \
  }                                                                                     \
  template <int N> Dual<N> operator op(const Dual<N> &a, double b) { return a op Dual<N>(b); } \
  template <int N> Dual<N> operator op(double a, const Dual<N> &b) { return Dual<N>(a) op b; }
PLX_DUAL_BIN(+, a.v + b.v, a.d[i] + b.d[i])
PLX_DUAL_BIN(-, a.v - b.v, a.d[i] - b.d[i])
PLX_DUAL_BIN(*, a.v * b.v, a.d[i] * b.v + a.v * b.d[i])
PLX_DUAL_BIN(/, a.v / b.v, (a.d[i] - a.v / b.v * b.d[i]) / b.v)
#undef PLX_DUAL_BIN
template <int N> Dual<N> operator-(const Dual<N> &a) { return chain(a, -a.v, -1); }
template <int N> Dual<N> sqrt(const Dual<N> &a) { const double s = std::sqrt(a.v); return chain(a, s, 0.5 / s); }
template <int N> Dual<N> sin(const Dual<N> &a) { return chain(a, std::sin(a.v), std::cos(a.v)); }
template <int N> Dual<N> cos(const Dual<N> &a) { return chain(a, std::cos(a.v), -std::sin(a.v)); }
template <int N> Dual<N> atan2(const Dual<N> &y, const Dual<N> &x) {
  const double q = x.v * x.v + y.v * y.v;
  Dual<N> r(std::atan2(y.v, x.v));
  for (int i = 0; i < N; ++i) r.d[i] = (x.v * y.d[i] - y.v * x.d[i]) / q;
  return r;
}
inline double valueOf(double x) { return x; }
template <int N> double valueOf(const Dual<N> &x) { return x.v; }
}  // namespace plx
