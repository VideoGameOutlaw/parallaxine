// Truncated signed distance fusion and marching cubes. The 256-case table is generated: face contours are
// traced with one rule for ambiguous faces, so neighbouring cells always agree and the surface has no cracks.
#include "core/parallel.hpp"
#include "dense/dense.hpp"
#include <algorithm>
#include <map>

namespace plx {

Tsdf::Tsdf(int x, int y, int z, const Vec3 &o, double voxelSize, double truncation)
    : nx(x), ny(y), nz(z), origin(o), voxel(voxelSize), trunc(truncation), d(size_t(x) * size_t(y) * size_t(z), 1.0f), w(d.size(), 0.0f) {}

void Tsdf::integrate(const Img &depth, const Camera &cam, const Pose &pose) {
  parallelFor(nz, [&](int z) {
    for (int y = 0; y < ny; ++y)
      for (int x = 0; x < nx; ++x) {
        const Vec3 q = pose * at(x, y, z);
        if (q[2] <= 1e-6) continue;
        const Vec2 u = cam.project(q);
        const int px = int(std::floor(u[0] + 0.5)), py = int(std::floor(u[1] + 0.5));
        if (px < 0 || py < 0 || px >= depth.w || py >= depth.h) continue;
        const double dz = double(depth.at(px, py));
        if (dz <= 0) continue;
        const double s = (dz - q[2]) / trunc;
        if (s < -1) continue;
        const size_t i = id(x, y, z);
        const float v = float(std::min(1.0, s));
        d[i] = (d[i] * w[i] + v) / (w[i] + 1);
        w[i] += 1;
      }
  });
}

namespace {
// Cube corners: bit 0 = x, bit 1 = y, bit 2 = z. Edges join corners that differ in one bit.
struct McTable {
  int edge[12][2];
  int edgeOf[8][8];
  std::vector<std::array<int, 3>> tri[256];
  McTable() {
    for (auto &r : edgeOf)
      for (int &v : r) v = -1;
    int n = 0;
    for (int a = 0; a < 8; ++a)
      for (int b = 1; b < 8; b <<= 1)
        if (!(a & b)) {
          edge[n][0] = a;
          edge[n][1] = a | b;
          edgeOf[a][a | b] = edgeOf[a | b][a] = n++;
        }
    for (int c = 1; c < 255; ++c) {
      // directed segments on each face, inside corners (bit set) on the left seen from outside
      int next[12];
      std::fill(next, next + 12, -1);
      for (int axis = 0; axis < 3; ++axis)
        for (int side = 0; side < 2; ++side) {
          const int u = 1 << ((axis + 1) % 3), v = 1 << ((axis + 2) % 3), base = side << axis;
          int q[4] = {base, base | u, base | u | v, base | v};  // counter-clockwise seen from +axis
          if (!side) std::swap(q[1], q[3]);                     // so always counter-clockwise seen from outside
          // walk the face boundary; every inside->outside crossing starts a segment that ends at the crossing
          // where the same inside run began, which keeps diagonal inside corners apart
          for (int k = 0; k < 4; ++k) {
            const bool in = c >> q[k] & 1, nx = c >> q[(k + 1) % 4] & 1;
            if (!in || nx) continue;
            int b = k;
            while (c >> q[(b + 3) % 4] & 1) b = (b + 3) % 4;
            const int from = edgeOf[q[k]][q[(k + 1) % 4]], to = edgeOf[q[(b + 3) % 4]][q[b]];
            next[from] = to;
          }
        }
      bool used[12] = {};
      for (int s = 0; s < 12; ++s) {
        if (next[s] < 0 || used[s]) continue;
        std::vector<int> loop;
        for (int e = s; !used[e]; e = next[e]) {
          used[e] = true;
          loop.push_back(e);
        }
        for (size_t k = 1; k + 1 < loop.size(); ++k) tri[c].push_back({loop[0], loop[k + 1], loop[k]});
      }
    }
  }
};
const McTable &mc() {
  static const McTable t;
  return t;
}
}  // namespace

Mesh Tsdf::mesh() const {
  Mesh m;
  std::map<std::pair<size_t, int>, int> vert;  // (voxel, axis) -> vertex
  const McTable &T = mc();
  for (int z = 0; z + 1 < nz; ++z)
    for (int y = 0; y + 1 < ny; ++y)
      for (int x = 0; x + 1 < nx; ++x) {
        int c = 0;
        bool seen = true;
        for (int k = 0; k < 8; ++k) {
          const size_t i = id(x + (k & 1), y + (k >> 1 & 1), z + (k >> 2));
          seen = seen && w[i] > 0;
          if (d[i] < 0) c |= 1 << k;
        }
        if (!seen || T.tri[c].empty()) continue;
        auto vertex = [&](int e) {
          const int a = T.edge[e][0], b = T.edge[e][1], axis = (a ^ b) == 1 ? 0 : (a ^ b) == 2 ? 1 : 2;
          const int ax = x + (a & 1), ay = y + (a >> 1 & 1), az = z + (a >> 2);
          const std::pair<size_t, int> key{id(ax, ay, az), axis};
          const auto it = vert.find(key);
          if (it != vert.end()) return it->second;
          const double da = double(d[key.first]), db = double(d[id(ax + (axis == 0), ay + (axis == 1), az + (axis == 2))]);
          Vec3 p = at(ax, ay, az);
          p[axis] += voxel * da / (da - db);
          m.v.push_back(p);
          return vert[key] = int(m.v.size()) - 1;
        };
        for (const auto &t : T.tri[c]) m.f.push_back({vertex(t[0]), vertex(t[1]), vertex(t[2])});
      }
  return m;
}
double meshArea(const Mesh &m) {
  double s = 0;
  for (auto &t : m.f) s += 0.5 * cross(m.v[size_t(t[1])] - m.v[size_t(t[0])], m.v[size_t(t[2])] - m.v[size_t(t[0])]).norm();
  return s;
}
double meshVolume(const Mesh &m) {
  double s = 0;
  for (auto &t : m.f) s += m.v[size_t(t[0])].dot(cross(m.v[size_t(t[1])], m.v[size_t(t[2])])) / 6;
  return s;
}
void meshTopology(const Mesh &m, int &openEdges, int &euler) {
  std::map<std::pair<int, int>, int> e;
  for (auto &t : m.f)
    for (int k = 0; k < 3; ++k) ++e[std::minmax(t[size_t(k)], t[size_t((k + 1) % 3)])];
  openEdges = 0;
  for (auto &q : e) openEdges += q.second != 2;
  euler = int(m.v.size()) - int(e.size()) + int(m.f.size());
}
}  // namespace plx
