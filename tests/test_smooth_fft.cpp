// Test the smooth FFT size selection algorithm
#include "adapt/smooth_fft.hpp"
#include <cstdio>
#include <stdexcept>

#define REQUIRE(cond) do { if(!(cond)) { \
  std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); return 1; } } while(0)

#define REQUIRE_THROWS(expr) do { \
  bool threw = false; \
  try { expr; } catch (const std::runtime_error&) { threw = true; } \
  if (!threw) { \
    std::fprintf(stderr, "REQUIRE_THROWS failed: %s (%s:%d)\n", #expr, __FILE__, __LINE__); return 1; } \
} while(0)

static bool is_smooth_2357(std::size_t n) {
  if (n == 0) return false;
  while (n % 2 == 0) n /= 2;
  while (n % 3 == 0) n /= 3;
  while (n % 5 == 0) n /= 5;
  while (n % 7 == 0) n /= 7;
  return n == 1;
}

int main() {
  std::printf("Testing smooth FFT size selection...\n");

  // Test 1: Basic smooth number selection
  std::printf("  basic selection: ");
  {
    auto n = adapt::next_smooth_2357(100, 1 << 16);
    REQUIRE(n >= 100);
    REQUIRE(is_smooth_2357(n));
    // Should be 100 itself (100 = 2^2 * 5^2)
    REQUIRE(n == 100);
  }
  std::printf("PASS\n");

  // Test 2: Powers of 2
  std::printf("  powers of 2: ");
  {
    REQUIRE(adapt::next_smooth_2357(1, 1 << 16) == 1);
    REQUIRE(adapt::next_smooth_2357(2, 1 << 16) == 2);
    REQUIRE(adapt::next_smooth_2357(4, 1 << 16) == 4);
    REQUIRE(adapt::next_smooth_2357(128, 1 << 16) == 128);
    REQUIRE(adapt::next_smooth_2357(256, 1 << 16) == 256);
  }
  std::printf("PASS\n");

  // Test 3: Non-smooth numbers round up correctly
  std::printf("  non-smooth roundup: ");
  {
    auto n = adapt::next_smooth_2357(11, 1 << 16);
    REQUIRE(n >= 11);
    REQUIRE(is_smooth_2357(n));
    REQUIRE(n == 12); // 12 = 2^2 * 3

    n = adapt::next_smooth_2357(13, 1 << 16);
    REQUIRE(n >= 13);
    REQUIRE(is_smooth_2357(n));
    REQUIRE(n == 14); // 14 = 2 * 7

    n = adapt::next_smooth_2357(17, 1 << 16);
    REQUIRE(n >= 17);
    REQUIRE(is_smooth_2357(n));
    REQUIRE(n == 18); // 18 = 2 * 3^2
  }
  std::printf("PASS\n");

  // Test 4: Result is always smooth
  std::printf("  all results smooth: ");
  {
    for (std::size_t target = 1; target <= 500; ++target) {
      auto n = adapt::next_smooth_2357(target, 1 << 16);
      REQUIRE(n >= target);
      REQUIRE(is_smooth_2357(n));
    }
  }
  std::printf("PASS\n");

  // Test 5: Result is minimal (smallest smooth >= target)
  std::printf("  result is minimal: ");
  {
    for (std::size_t target = 1; target <= 300; ++target) {
      auto n = adapt::next_smooth_2357(target, 1 << 16);
      // Check no smaller smooth exists between target and n
      for (std::size_t k = target; k < n; ++k) {
        REQUIRE(!is_smooth_2357(k));
      }
    }
  }
  std::printf("PASS\n");

  // Test 6: max_n constraint
  std::printf("  max_n constraint: ");
  {
    // 11 needs at least 12, which should work with max_n = 12
    auto n = adapt::next_smooth_2357(11, 12);
    REQUIRE(n == 12);

    // But max_n = 11 should fail (11 is prime, not smooth)
    REQUIRE_THROWS(adapt::next_smooth_2357(11, 11));
  }
  std::printf("PASS\n");

  // Test 7: Large numbers
  std::printf("  large numbers: ");
  {
    auto n = adapt::next_smooth_2357(1000, 1 << 16);
    REQUIRE(n >= 1000);
    REQUIRE(is_smooth_2357(n));
    REQUIRE(n == 1000); // 1000 = 2^3 * 5^3
  }
  std::printf("PASS\n");

  // Test 8: target=0 edge case
  std::printf("  target=0: ");
  {
    auto n = adapt::next_smooth_2357(0, 1 << 16);
    REQUIRE(n == 1);
  }
  std::printf("PASS\n");

  std::printf("All smooth FFT tests passed!\n");
  return 0;
}
