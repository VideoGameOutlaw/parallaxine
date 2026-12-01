// Static row partition over at most four threads. Results never depend on the thread count
// because every row writes only its own output.
#pragma once
#include <algorithm>
#include <thread>
#include <vector>

namespace plx {
inline int &threadLimit() {
  static int n = 4;
  return n;
}
template <class F> void parallelFor(int n, F &&f) {
  const int hw = std::max(1, int(std::thread::hardware_concurrency()));
  const int k = std::min({4, threadLimit(), hw, n});
  if (k <= 1) {
    for (int i = 0; i < n; ++i) f(i);
    return;
  }
  std::vector<std::thread> ts;
  for (int t = 1; t < k; ++t)
    ts.emplace_back([&, t] {
      for (int i = int(long(n) * t / k); i < int(long(n) * (t + 1) / k); ++i) f(i);
    });
  for (int i = 0; i < n / k; ++i) f(i);
  for (auto &t : ts) t.join();
}
}  // namespace plx
