// Test parameter validation and error handling
#include "adapt/adaptive_fir.hpp"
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

int main() {
  std::printf("Testing parameter validation...\n");

  // Test 1: filter_len == 0 should throw
  std::printf("  filter_len=0: ");
  REQUIRE_THROWS(adapt::AdaptiveFIR<float>(0, adapt::Algorithm::LMS));
  std::printf("PASS\n");

  // Test 2: negative mu should throw
  std::printf("  negative mu: ");
  {
    adapt::Params p;
    p.mu = -0.1f;
    REQUIRE_THROWS(adapt::AdaptiveFIR<float>(16, adapt::Algorithm::LMS, p));
  }
  std::printf("PASS\n");

  // Test 3: eps == 0 should throw
  std::printf("  eps=0: ");
  {
    adapt::Params p;
    p.eps = 0.0f;
    REQUIRE_THROWS(adapt::AdaptiveFIR<float>(16, adapt::Algorithm::NLMS, p));
  }
  std::printf("PASS\n");

  // Test 4: negative eps should throw
  std::printf("  negative eps: ");
  {
    adapt::Params p;
    p.eps = -1e-6f;
    REQUIRE_THROWS(adapt::AdaptiveFIR<float>(16, adapt::Algorithm::NLMS, p));
  }
  std::printf("PASS\n");

  // Test 5: max_nfft=0 should throw
  std::printf("  max_nfft=0: ");
  {
    adapt::Params p;
    p.max_nfft = 0;
    REQUIRE_THROWS(adapt::AdaptiveFIR<float>(64, adapt::Algorithm::BLOCK_LMS, p));
  }
  std::printf("PASS\n");

  // Test 6: set_mu with negative should throw
  std::printf("  set_mu negative: ");
  {
    adapt::AdaptiveFIR<float> af(16, adapt::Algorithm::LMS);
    REQUIRE_THROWS(af.set_mu(-0.5f));
  }
  std::printf("PASS\n");

  // Test 7: set_eps with zero should throw
  std::printf("  set_eps zero: ");
  {
    adapt::AdaptiveFIR<float> af(16, adapt::Algorithm::LMS);
    REQUIRE_THROWS(af.set_eps(0.0f));
  }
  std::printf("PASS\n");

  // Test 8: set_weights size mismatch should throw
  std::printf("  set_weights mismatch: ");
  {
    adapt::AdaptiveFIR<float> af(16, adapt::Algorithm::LMS);
    std::vector<float> bad_w(10, 0.0f);
    REQUIRE_THROWS(af.set_weights(bad_w));
  }
  std::printf("PASS\n");

  // Test 9: x/d size mismatch should throw
  std::printf("  x/d size mismatch: ");
  {
    adapt::AdaptiveFIR<float> af(16, adapt::Algorithm::LMS);
    std::vector<float> x(100), d(50);
    REQUIRE_THROWS(af.process(
      adapt::Span<const float>(x.data(), x.size()),
      adapt::Span<const float>(d.data(), d.size())));
  }
  std::printf("PASS\n");

  // Test 10: y_out size mismatch should throw
  std::printf("  y_out size mismatch: ");
  {
    adapt::AdaptiveFIR<float> af(16, adapt::Algorithm::LMS);
    std::vector<float> x(100), d(100), y(50);
    REQUIRE_THROWS(af.process(
      adapt::Span<const float>(x.data(), x.size()),
      adapt::Span<const float>(d.data(), d.size()),
      adapt::Span<float>(y.data(), y.size())));
  }
  std::printf("PASS\n");

  // Test 11: mu=0 is valid (frozen weights)
  std::printf("  mu=0 valid: ");
  {
    adapt::Params p;
    p.mu = 0.0f;
    adapt::AdaptiveFIR<float> af(16, adapt::Algorithm::LMS, p);
    // Should not throw
    std::vector<float> x(100, 1.0f), d(100, 1.0f);
    af.process(
      adapt::Span<const float>(x.data(), x.size()),
      adapt::Span<const float>(d.data(), d.size()));
  }
  std::printf("PASS\n");

  // Test 12: empty input should be no-op
  std::printf("  empty input: ");
  {
    adapt::AdaptiveFIR<float> af(16, adapt::Algorithm::LMS);
    af.process(adapt::Span<const float>(), adapt::Span<const float>());
  }
  std::printf("PASS\n");

  std::printf("All parameter validation tests passed!\n");
  return 0;
}
