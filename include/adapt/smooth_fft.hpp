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

  for (std::size_t n2 = 1; n2 <= max_n; ) {
    for (std::size_t n3 = n2; n3 <= max_n; ) {
      for (std::size_t n5 = n3; n5 <= max_n; ) {
        for (std::size_t n7 = n5; n7 <= max_n; ) {
          if (n7 >= target && n7 < best) best = n7;
          if (n7 > max_n / 7) break;
          n7 *= 7;
        }
        if (n5 > max_n / 5) break;
        n5 *= 5;
      }
      if (n3 > max_n / 3) break;
      n3 *= 3;
    }
    if (n2 > max_n / 2) break;
    n2 *= 2;
  }

  if (best == std::numeric_limits<std::size_t>::max()) {
    throw std::runtime_error("No smooth FFT size (2,3,5,7) found within max_n");
  }
  return best;
}

} // namespace adapt
