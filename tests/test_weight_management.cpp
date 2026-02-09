// Test weight get/set/reset and state management
#include "adapt/adaptive_fir.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <complex>

#define REQUIRE(cond) do { if(!(cond)) { \
  std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); return 1; } } while(0)

using cf32 = std::complex<float>;

int main() {
  std::mt19937 rng(42);
  std::normal_distribution<float> gauss(0.0f, 1.0f);

  std::printf("Testing weight management...\n");

  // Test 1: Initial weights are zero
  std::printf("  initial weights zero: ");
  {
    adapt::AdaptiveFIR<float> af(16, adapt::Algorithm::LMS);
    for (std::size_t k = 0; k < 16; ++k)
      REQUIRE(af.weights()[k] == 0.0f);
  }
  std::printf("PASS\n");

  // Test 2: set_weights and get_weights roundtrip
  std::printf("  set/get weights roundtrip: ");
  {
    adapt::AdaptiveFIR<float> af(16, adapt::Algorithm::LMS);
    std::vector<float> w(16);
    for (std::size_t k = 0; k < 16; ++k) w[k] = gauss(rng);
    af.set_weights(w);
    for (std::size_t k = 0; k < 16; ++k)
      REQUIRE(af.weights()[k] == w[k]);
  }
  std::printf("PASS\n");

  // Test 3: set_weights with FFT path (triggers sync_W_from_w)
  std::printf("  set_weights FFT path: ");
  {
    adapt::AdaptiveFIR<float> af(64, adapt::Algorithm::BLOCK_LMS);
    std::vector<float> w(64);
    for (std::size_t k = 0; k < 64; ++k) w[k] = gauss(rng);
    af.set_weights(w);
    for (std::size_t k = 0; k < 64; ++k)
      REQUIRE(af.weights()[k] == w[k]);
  }
  std::printf("PASS\n");

  // Test 4: reset_state clears weights to zero
  std::printf("  reset_state clears weights: ");
  {
    adapt::Params p; p.mu = 0.01f;
    adapt::AdaptiveFIR<float> af(16, adapt::Algorithm::LMS, p);
    std::vector<float> x(100), d(100);
    for (auto& v : x) v = gauss(rng);
    for (auto& v : d) v = gauss(rng);
    af.process(adapt::Span<const float>(x.data(), 100),
               adapt::Span<const float>(d.data(), 100));
    // Weights should be non-zero now
    bool any_nonzero = false;
    for (std::size_t k = 0; k < 16; ++k)
      if (af.weights()[k] != 0.0f) any_nonzero = true;
    REQUIRE(any_nonzero);

    af.reset_state();
    for (std::size_t k = 0; k < 16; ++k)
      REQUIRE(af.weights()[k] == 0.0f);
  }
  std::printf("PASS\n");

  // Test 5: Frozen weights (mu=0) - output is deterministic convolution
  std::printf("  frozen weights (mu=0): ");
  {
    adapt::Params p; p.mu = 0.0f;
    adapt::AdaptiveFIR<float> af(8, adapt::Algorithm::LMS, p);
    std::vector<float> w = {0.5f, -0.2f, 0.1f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    af.set_weights(w);

    const std::size_t N = 100;
    std::vector<float> x(N), d(N, 0.0f), y(N);
    for (std::size_t n = 0; n < N; ++n) x[n] = gauss(rng);

    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N),
               adapt::Span<float>(y.data(), N));

    // Verify y[n] = sum w[k] * x[n-k] (w is real, so conj(w) = w)
    for (std::size_t n = 0; n < N; ++n) {
      float expected = 0.0f;
      for (std::size_t k = 0; k < 8; ++k)
        if (n >= k) expected += w[k] * x[n - k];
      REQUIRE(std::fabs(y[n] - expected) < 1e-5f);
    }

    // Weights should be unchanged
    for (std::size_t k = 0; k < 8; ++k)
      REQUIRE(af.weights()[k] == w[k]);
  }
  std::printf("PASS\n");

  // Test 6: Complex frozen weights
  std::printf("  complex frozen weights: ");
  {
    adapt::Params p; p.mu = 0.0f;
    adapt::AdaptiveFIR<cf32> af(4, adapt::Algorithm::LMS, p);
    std::vector<cf32> w = {cf32(0.5f, 0.1f), cf32(-0.2f, 0.3f), cf32(0.0f, 0.0f), cf32(0.1f, -0.05f)};
    af.set_weights(w);

    const std::size_t N = 50;
    std::vector<cf32> x(N), d(N, cf32(0, 0)), y(N);
    for (std::size_t n = 0; n < N; ++n) x[n] = cf32(gauss(rng), gauss(rng));

    af.process(adapt::Span<const cf32>(x.data(), N),
               adapt::Span<const cf32>(d.data(), N),
               adapt::Span<cf32>(y.data(), N));

    // Verify y[n] = sum conj(w[k]) * x[n-k]
    for (std::size_t n = 0; n < N; ++n) {
      cf32 expected(0, 0);
      for (std::size_t k = 0; k < 4; ++k)
        if (n >= k) expected += std::conj(w[k]) * x[n - k];
      REQUIRE(std::abs(y[n] - expected) < 1e-5f);
    }
  }
  std::printf("PASS\n");

  // Test 7: Complex set_weights FFT path roundtrip
  std::printf("  complex set_weights FFT roundtrip: ");
  {
    adapt::AdaptiveFIR<cf32> af(64, adapt::Algorithm::BLOCK_LMS);
    std::vector<cf32> w(64);
    for (std::size_t k = 0; k < 64; ++k) w[k] = cf32(gauss(rng), gauss(rng));
    af.set_weights(w);
    for (std::size_t k = 0; k < 64; ++k) {
      REQUIRE(std::abs(af.weights()[k] - w[k]) < 1e-10f);
    }
  }
  std::printf("PASS\n");

  // Test 8: filter_len accessor
  std::printf("  filter_len accessor: ");
  {
    adapt::AdaptiveFIR<float> af1(16, adapt::Algorithm::LMS);
    REQUIRE(af1.filter_len() == 16);
    adapt::AdaptiveFIR<float> af2(256, adapt::Algorithm::BLOCK_NLMS);
    REQUIRE(af2.filter_len() == 256);
  }
  std::printf("PASS\n");

  // Test 9: algorithm accessor
  std::printf("  algorithm accessor: ");
  {
    adapt::AdaptiveFIR<float> af(16, adapt::Algorithm::NLMS);
    REQUIRE(af.algorithm() == adapt::Algorithm::NLMS);
  }
  std::printf("PASS\n");

  // Test 10: mu/eps accessors
  std::printf("  mu/eps accessors: ");
  {
    adapt::Params p; p.mu = 0.05f; p.eps = 1e-4f;
    adapt::AdaptiveFIR<float> af(16, adapt::Algorithm::LMS, p);
    REQUIRE(af.mu() == 0.05f);
    REQUIRE(af.eps() == 1e-4f);
    af.set_mu(0.1f);
    REQUIRE(af.mu() == 0.1f);
    af.set_eps(1e-3f);
    REQUIRE(af.eps() == 1e-3f);
  }
  std::printf("PASS\n");

  std::printf("All weight management tests passed!\n");
  return 0;
}
