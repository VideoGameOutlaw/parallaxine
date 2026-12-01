// Minimal test harness: registered cases, checks that print values, name filter, table output.
#pragma once
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

struct TestCase { const char *name; std::function<void()> fn; };
std::vector<TestCase> &testCases();
extern int gFailures, gChecks;
struct Register { Register(const char *n, std::function<void()> f) { testCases().push_back({n, std::move(f)}); } };
#define TEST(id)                                  \
  static void test_##id();                        \
  static Register reg_##id(#id, test_##id);       \
  static void test_##id()
#define CHECK(c)                                                        \
  do {                                                                  \
    ++gChecks;                                                          \
    if (!(c)) {                                                         \
      ++gFailures;                                                      \
      std::printf("    FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);      \
    }                                                                   \
  } while (0)
#define CHECK_LT(a, b)                                                                                     \
  do {                                                                                                     \
    ++gChecks;                                                                                             \
    const double va_ = double(a), vb_ = double(b);                                                         \
    if (!(va_ < vb_)) {                                                                                    \
      ++gFailures;                                                                                         \
      std::printf("    FAIL %s:%d  %s = %.6g is not below %.6g\n", __FILE__, __LINE__, #a, va_, vb_);      \
    }                                                                                                      \
  } while (0)
#define CHECK_NEAR(a, b, e) CHECK_LT(std::abs(double(a) - double(b)), e)
#define NOTE(...) (std::printf("    "), std::printf(__VA_ARGS__), std::printf("\n"))
