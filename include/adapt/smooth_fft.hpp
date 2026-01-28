#pragma once
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace adapt {

// Return the smallest integer >= target whose prime factors are among {2,3,5,7}.
// If no such number <= max_n is found, throws.
inline std::size_t next_smooth_2357(std::size_t target, std::size_t max_n) {
  if (target <= 1) return 1;
  std::size_t best = std::numeric_limits<std::size_t>::max();

  // Helper to check multiplication overflow
  auto safe_mul = [](std::size_t a, std::size_t b, std::size_t limit) -> bool {
    return a <= limit / b;
  };

  for (std::size_t n2 = 1; n2 <= max_n; ) {
    for (std::size_t n3 = n2; n3 <= max_n; ) {
      for (std::size_t n5 = n3; n5 <= max_n; ) {
        for (std::size_t n7 = n5; n7 <= max_n; ) {
          if (n7 >= target && n7 < best) best = n7;
          if (!safe_mul(n7, 7, max_n)) break;
          n7 *= 7;
        }
        if (!safe_mul(n5, 5, max_n)) break;
        n5 *= 5;
      }
      if (!safe_mul(n3, 3, max_n)) break;
      n3 *= 3;
    }
    if (!safe_mul(n2, 2, max_n)) break;
    n2 *= 2;
  }

  if (best == std::numeric_limits<std::size_t>::max()) {
    throw std::runtime_error("No smooth FFT size (2,3,5,7) found within max_n");
  }
  return best;
}

} // namespace adapt
