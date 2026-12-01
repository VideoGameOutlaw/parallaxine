#include "test.hpp"
#include <chrono>
#include <cstring>

std::vector<TestCase> &testCases() {
  static std::vector<TestCase> v;
  return v;
}
int gFailures = 0, gChecks = 0;

int main(int argc, char **argv) {
  int bad = 0, run = 0;
  for (const TestCase &t : testCases()) {
    bool want = argc < 2;
    for (int i = 1; i < argc; ++i) want = want || std::strstr(t.name, argv[i]);
    if (!want) continue;
    const int before = gFailures, c0 = gChecks;
    const auto t0 = std::chrono::steady_clock::now();
    std::printf("%s\n", t.name);
    std::fflush(stdout);
    try {
      t.fn();
    } catch (const std::exception &e) {
      ++gFailures;
      std::printf("    FAIL exception: %s\n", e.what());
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("    %s  %d checks  %.2f s\n", gFailures == before ? "ok" : "FAILED", gChecks - c0, s);
    ++run;
    bad += gFailures != before;
  }
  std::printf("%d tests, %d checks, %d failed\n", run, gChecks, bad);
  return bad || !run ? 1 : 0;
}
