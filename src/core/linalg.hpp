// Fixed-size and dynamic matrices with the dense decompositions the rest of the engine needs.
#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace plx {

template <int R, int C, class T = double> struct Mat {
  std::array<T, R * C> a{};
  T &operator()(int i, int j) { return a[i * C + j]; }
  const T &operator()(int i, int j) const { return a[i * C + j]; }
  T &operator[](int i) { return a[i]; }
  const T &operator[](int i) const { return a[i]; }
  static Mat identity() {
    Mat m;
    for (int i = 0; i < (R < C ? R : C); ++i) m(i, i) = T(1);
    return m;
  }
  Mat<C, R, T> t() const {
    Mat<C, R, T> r;
    for (int i = 0; i < R; ++i)
      for (int j = 0; j < C; ++j) r(j, i) = (*this)(i, j);
    return r;
  }
  Mat operator+(const Mat &o) const { Mat r; for (int i = 0; i < R * C; ++i) r.a[i] = a[i] + o.a[i]; return r; }
  Mat operator-(const Mat &o) const { Mat r; for (int i = 0; i < R * C; ++i) r.a[i] = a[i] - o.a[i]; return r; }
  Mat operator-() const { Mat r; for (int i = 0; i < R * C; ++i) r.a[i] = -a[i]; return r; }
  Mat operator*(T s) const { Mat r; for (int i = 0; i < R * C; ++i) r.a[i] = a[i] * s; return r; }
  Mat operator/(T s) const { Mat r; for (int i = 0; i < R * C; ++i) r.a[i] = a[i] / s; return r; }
  Mat &operator+=(const Mat &o) { for (int i = 0; i < R * C; ++i) a[i] = a[i] + o.a[i]; return *this; }
  Mat &operator-=(const Mat &o) { for (int i = 0; i < R * C; ++i) a[i] = a[i] - o.a[i]; return *this; }
  template <int K> Mat<R, K, T> operator*(const Mat<C, K, T> &o) const {
    Mat<R, K, T> r;
    for (int i = 0; i < R; ++i)
      for (int k = 0; k < C; ++k) {
        const T v = (*this)(i, k);
        for (int j = 0; j < K; ++j) r(i, j) = r(i, j) + v * o(k, j);
      }
    return r;
  }
  T dot(const Mat &o) const { T s(0); for (int i = 0; i < R * C; ++i) s = s + a[i] * o.a[i]; return s; }
  double norm() const { return std::sqrt(double(dot(*this))); }
  T trace() const { T s(0); for (int i = 0; i < R; ++i) s = s + (*this)(i, i); return s; }
};
template <int R, int C, class T> Mat<R, C, T> operator*(double s, const Mat<R, C, T> &m) { return m * T(s); }

using Mat3 = Mat<3, 3>;
using Mat34 = Mat<3, 4>;
using Vec2 = Mat<2, 1>;
using Vec3 = Mat<3, 1>;
using Vec4 = Mat<4, 1>;
template <class T> using V3 = Mat<3, 1, T>;

inline Vec2 vec2(double x, double y) { Vec2 v; v[0] = x; v[1] = y; return v; }
inline Vec3 vec3(double x, double y, double z) { Vec3 v; v[0] = x; v[1] = y; v[2] = z; return v; }
inline Vec3 hom(const Vec2 &p) { return vec3(p[0], p[1], 1); }
inline Vec2 dehom(const Vec3 &p) { return vec2(p[0] / p[2], p[1] / p[2]); }
inline Vec3 cross(const Vec3 &a, const Vec3 &b) {
  return vec3(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
}
inline Vec3 normalized(const Vec3 &v) { return v / v.norm(); }
inline Mat3 skew(const Vec3 &v) {
  Mat3 m;
  m(0, 1) = -v[2]; m(0, 2) = v[1]; m(1, 0) = v[2]; m(1, 2) = -v[0]; m(2, 0) = -v[1]; m(2, 1) = v[0];
  return m;
}
inline Mat3 outer(const Vec3 &a, const Vec3 &b) { return a * b.t(); }
inline Mat3 diag3(double a, double b, double c) { Mat3 m; m(0, 0) = a; m(1, 1) = b; m(2, 2) = c; return m; }
double det(const Mat3 &m);
Mat3 inverse(const Mat3 &m);
Mat3 cofactor(const Mat3 &m);
inline Vec3 col(const Mat3 &m, int j) { return vec3(m(0, j), m(1, j), m(2, j)); }
inline Vec3 row(const Mat3 &m, int i) { return vec3(m(i, 0), m(i, 1), m(i, 2)); }

// Dynamic dense matrix, row major.
struct MatX {
  int r = 0, c = 0;
  std::vector<double> a;
  MatX() = default;
  MatX(int rows, int cols) : r(rows), c(cols), a(size_t(rows) * size_t(cols), 0.0) {}
  double &operator()(int i, int j) { return a[size_t(i) * size_t(c) + size_t(j)]; }
  double operator()(int i, int j) const { return a[size_t(i) * size_t(c) + size_t(j)]; }
  MatX t() const;
  MatX operator*(const MatX &o) const;
  static MatX identity(int n);
};
using VecX = std::vector<double>;

struct Svd { MatX u; VecX s; MatX v; };  // a = u diag(s) v^T, s descending
Svd svd(const MatX &a);                  // one-sided Jacobi, any shape
struct Svd3 { Mat3 u; Vec3 s; Mat3 v; };
Svd3 svd3(const Mat3 &m);
// Symmetric eigen-decomposition by cyclic Jacobi, eigenvalues ascending, vectors in columns.
void symEig(const MatX &a, VecX &w, MatX &v);
bool solveLU(MatX a, VecX b, VecX &x);          // partial pivoting
bool solveCholesky(const MatX &a, const VecX &b, VecX &x);
bool choleskyFactor(MatX &a);                   // lower triangle in place
MatX inverseSpd(const MatX &a);
VecX lstsq(const MatX &a, const VecX &b);       // Householder QR
MatX nullspaceRows(const MatX &a);              // orthonormal basis of null(a), one vector per row (r < c, full row rank)
VecX nullVector(const MatX &a);                 // right singular vector of the smallest singular value
Mat3 nearestRotation(const Mat3 &m);

// Real polynomial roots; coefficients from the constant term up.
double polyEval(const VecX &p, double x);
std::vector<double> realRootsSturm(VecX p, double tol = 1e-13);
std::vector<double> realRootsInterlace(VecX p);  // recursion on the derivative
int sturmCount(const VecX &p, double lo, double hi);

}  // namespace plx
