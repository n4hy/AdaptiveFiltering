// Test edge cases: M=1, single sample, very small/large filters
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

  std::printf("Testing edge cases...\n");

  // Test 1: M=1 (single tap) - LMS
  std::printf("  M=1 LMS: ");
  {
    adapt::Params p; p.mu = 0.05f;
    adapt::AdaptiveFIR<float> af(1, adapt::Algorithm::LMS, p);
    const std::size_t N = 5000;
    std::vector<float> x(N), d(N);
    float h_true = 0.7f;
    for (std::size_t n = 0; n < N; ++n) {
      x[n] = gauss(rng);
      d[n] = h_true * x[n] + 0.01f * gauss(rng);
    }
    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N));
    float err = std::fabs(af.weights()[0] - h_true);
    REQUIRE(err < 0.05f);
  }
  std::printf("PASS\n");

  // Test 2: M=1 complex - NLMS
  std::printf("  M=1 complex NLMS: ");
  {
    adapt::Params p; p.mu = 0.5f; p.eps = 1e-4f;
    adapt::AdaptiveFIR<cf32> af(1, adapt::Algorithm::NLMS, p);
    const std::size_t N = 3000;
    std::vector<cf32> x(N), d(N);
    cf32 h_true(0.5f, -0.3f);
    for (std::size_t n = 0; n < N; ++n) {
      x[n] = cf32(gauss(rng), gauss(rng));
      d[n] = std::conj(h_true) * x[n] + cf32(0.01f * gauss(rng), 0.01f * gauss(rng));
    }
    af.process(adapt::Span<const cf32>(x.data(), N),
               adapt::Span<const cf32>(d.data(), N));
    float err = std::abs(af.weights()[0] - h_true);
    REQUIRE(err < 0.1f);
  }
  std::printf("PASS\n");

  // Test 3: M=2 - boundary between 1 and typical
  std::printf("  M=2 LMS: ");
  {
    adapt::Params p; p.mu = 0.02f;
    adapt::AdaptiveFIR<float> af(2, adapt::Algorithm::LMS, p);
    const std::size_t N = 10000;
    std::vector<float> x(N), d(N);
    std::vector<float> h_true = {0.6f, -0.3f};
    for (std::size_t n = 0; n < N; ++n) {
      x[n] = gauss(rng);
      float acc = 0.0f;
      for (std::size_t k = 0; k < 2; ++k) if (n >= k) acc += h_true[k] * x[n-k];
      d[n] = acc + 0.01f * gauss(rng);
    }
    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N));
    float nmse = 0, ref = 0;
    for (std::size_t k = 0; k < 2; ++k) {
      float e = af.weights()[k] - h_true[k];
      nmse += e * e;
      ref += h_true[k] * h_true[k];
    }
    REQUIRE(nmse / (ref + 1e-9f) < 0.1f);
  }
  std::printf("PASS\n");

  // Test 4: Single sample processing (one at a time)
  std::printf("  single sample processing: ");
  {
    adapt::Params p; p.mu = 0.01f;
    adapt::AdaptiveFIR<float> af1(8, adapt::Algorithm::LMS, p);
    adapt::AdaptiveFIR<float> af2(8, adapt::Algorithm::LMS, p);

    const std::size_t N = 500;
    std::vector<float> x(N), d(N), y1(N), y2(N);
    for (std::size_t n = 0; n < N; ++n) {
      x[n] = gauss(rng);
      d[n] = gauss(rng);
    }

    // Process all at once
    af1.process(adapt::Span<const float>(x.data(), N),
                adapt::Span<const float>(d.data(), N),
                adapt::Span<float>(y1.data(), N));

    // Process one at a time
    for (std::size_t n = 0; n < N; ++n) {
      af2.process(adapt::Span<const float>(&x[n], 1),
                  adapt::Span<const float>(&d[n], 1),
                  adapt::Span<float>(&y2[n], 1));
    }

    // Results should be identical
    for (std::size_t n = 0; n < N; ++n) {
      REQUIRE(std::fabs(y1[n] - y2[n]) < 1e-6f);
    }
    // Weights should match
    for (std::size_t k = 0; k < 8; ++k) {
      REQUIRE(std::fabs(af1.weights()[k] - af2.weights()[k]) < 1e-6f);
    }
  }
  std::printf("PASS\n");

  // Test 5: M=33 (just above FFT threshold for block algorithms)
  std::printf("  M=33 Block NLMS FFT path: ");
  {
    adapt::Params p; p.mu = 0.3f; p.eps = 1e-3f;
    adapt::AdaptiveFIR<float> af(33, adapt::Algorithm::BLOCK_NLMS, p);
    const std::size_t N = 20000;
    std::vector<float> x(N), d(N);
    std::vector<float> h_true(33, 0.0f);
    h_true[0] = 0.5f; h_true[16] = -0.2f; h_true[32] = 0.1f;
    for (std::size_t n = 0; n < N; ++n) {
      x[n] = gauss(rng);
      float acc = 0.0f;
      for (std::size_t k = 0; k < 33; ++k) if (n >= k) acc += h_true[k] * x[n-k];
      d[n] = acc + 0.01f * gauss(rng);
    }
    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N));
    float nmse = 0, ref = 0;
    for (std::size_t k = 0; k < 33; ++k) {
      float e = af.weights()[k] - h_true[k];
      nmse += e * e;
      ref += h_true[k] * h_true[k];
    }
    REQUIRE(nmse / (ref + 1e-9f) < 0.3f);
  }
  std::printf("PASS\n");

  // Test 6: M=32 (exactly at threshold - should use time domain)
  std::printf("  M=32 Block LMS time domain: ");
  {
    adapt::Params p; p.mu = 0.005f;
    adapt::AdaptiveFIR<float> af(32, adapt::Algorithm::BLOCK_LMS, p);
    const std::size_t N = 20000;
    std::vector<float> x(N), d(N);
    std::vector<float> h_true(32, 0.0f);
    h_true[0] = 0.6f; h_true[10] = -0.15f; h_true[31] = 0.08f;
    for (std::size_t n = 0; n < N; ++n) {
      x[n] = gauss(rng);
      float acc = 0.0f;
      for (std::size_t k = 0; k < 32; ++k) if (n >= k) acc += h_true[k] * x[n-k];
      d[n] = acc + 0.01f * gauss(rng);
    }
    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N));
    float nmse = 0, ref = 0;
    for (std::size_t k = 0; k < 32; ++k) {
      float e = af.weights()[k] - h_true[k];
      nmse += e * e;
      ref += h_true[k] * h_true[k];
    }
    REQUIRE(nmse / (ref + 1e-9f) < 0.3f);
  }
  std::printf("PASS\n");

  std::printf("All edge case tests passed!\n");
  return 0;
}
