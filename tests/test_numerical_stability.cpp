// Test numerical stability: large signal amplitudes, near-zero inputs, conditioning
#include "adapt/adaptive_fir.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <complex>
#include <limits>

#define REQUIRE(cond) do { if(!(cond)) { \
  std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); return 1; } } while(0)

using cf32 = std::complex<float>;

static bool is_finite(float v) { return std::isfinite(v); }
static bool is_finite(cf32 v) { return std::isfinite(v.real()) && std::isfinite(v.imag()); }

int main() {
  std::mt19937 rng(42);
  std::normal_distribution<float> gauss(0.0f, 1.0f);

  std::printf("Testing numerical stability...\n");

  // Test 1: Very large signal amplitude - NLMS should handle it
  std::printf("  large amplitude NLMS: ");
  {
    const std::size_t M = 16, N = 10000;
    adapt::Params p; p.mu = 0.5f; p.eps = 1e-3f;
    adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::NLMS, p);

    std::vector<float> h(M, 0.0f);
    h[0] = 0.7f; h[5] = -0.2f;

    std::vector<float> x(N), d(N);
    float scale = 1e4f;
    for (std::size_t n = 0; n < N; ++n) x[n] = scale * gauss(rng);
    for (std::size_t n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) acc += h[k] * x[n - k];
      d[n] = acc;
    }

    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N));

    // All weights should be finite
    for (std::size_t k = 0; k < M; ++k)
      REQUIRE(is_finite(af.weights()[k]));

    // Should still converge reasonably
    float err = 0, ref = 0;
    for (std::size_t k = 0; k < M; ++k) {
      float e = af.weights()[k] - h[k];
      err += e * e;
      ref += h[k] * h[k];
    }
    REQUIRE(err / (ref + 1e-9f) < 0.3f);
  }
  std::printf("PASS\n");

  // Test 2: Very small signal amplitude - should not underflow
  std::printf("  small amplitude NLMS: ");
  {
    const std::size_t M = 16, N = 10000;
    adapt::Params p; p.mu = 0.5f; p.eps = 1e-12f;
    adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::NLMS, p);

    std::vector<float> h(M, 0.0f);
    h[0] = 0.7f; h[5] = -0.2f;

    std::vector<float> x(N), d(N);
    float scale = 1e-4f;
    for (std::size_t n = 0; n < N; ++n) x[n] = scale * gauss(rng);
    for (std::size_t n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) acc += h[k] * x[n - k];
      d[n] = acc;
    }

    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N));

    for (std::size_t k = 0; k < M; ++k)
      REQUIRE(is_finite(af.weights()[k]));
  }
  std::printf("PASS\n");

  // Test 3: Zero input signal - should not diverge
  std::printf("  zero input signal: ");
  {
    const std::size_t M = 16, N = 100;
    adapt::Params p; p.mu = 0.5f; p.eps = 1e-3f;
    adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::NLMS, p);

    std::vector<float> x(N, 0.0f), d(N, 0.0f);
    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N));

    // Weights should remain zero (no excitation)
    for (std::size_t k = 0; k < M; ++k)
      REQUIRE(af.weights()[k] == 0.0f);
  }
  std::printf("PASS\n");

  // Test 4: Impulse response - single non-zero sample
  std::printf("  impulse response: ");
  {
    const std::size_t M = 8, N = 1000;
    adapt::Params p; p.mu = 0.5f; p.eps = 1e-3f;
    adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::NLMS, p);

    std::vector<float> x(N, 0.0f), d(N, 0.0f);
    x[0] = 1.0f;  // Single impulse
    d[0] = 0.7f;   // Desired response to impulse

    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N));

    for (std::size_t k = 0; k < M; ++k)
      REQUIRE(is_finite(af.weights()[k]));
  }
  std::printf("PASS\n");

  // Test 5: Complex large amplitude
  std::printf("  complex large amplitude: ");
  {
    const std::size_t M = 16, N = 10000;
    adapt::Params p; p.mu = 0.5f; p.eps = 1e-3f;
    adapt::AdaptiveFIR<cf32> af(M, adapt::Algorithm::NLMS, p);

    std::vector<cf32> h(M, cf32(0, 0));
    h[0] = cf32(0.5f, 0.1f);

    std::vector<cf32> x(N), d(N);
    float scale = 1e3f;
    for (std::size_t n = 0; n < N; ++n)
      x[n] = cf32(scale * gauss(rng), scale * gauss(rng));
    for (std::size_t n = 0; n < N; ++n) {
      cf32 acc(0, 0);
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) acc += std::conj(h[k]) * x[n - k];
      d[n] = acc;
    }

    af.process(adapt::Span<const cf32>(x.data(), N),
               adapt::Span<const cf32>(d.data(), N));

    for (std::size_t k = 0; k < M; ++k)
      REQUIRE(is_finite(af.weights()[k]));
  }
  std::printf("PASS\n");

  // Test 6: Alternating large/small samples
  std::printf("  alternating amplitude: ");
  {
    const std::size_t M = 8, N = 5000;
    adapt::Params p; p.mu = 0.5f; p.eps = 1e-3f;
    adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::NLMS, p);

    std::vector<float> h(M, 0.0f);
    h[0] = 0.5f; h[3] = -0.2f;

    std::vector<float> x(N), d(N);
    for (std::size_t n = 0; n < N; ++n) {
      float scale = (n % 2 == 0) ? 100.0f : 0.01f;
      x[n] = scale * gauss(rng);
    }
    for (std::size_t n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) acc += h[k] * x[n - k];
      d[n] = acc;
    }

    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N));

    for (std::size_t k = 0; k < M; ++k)
      REQUIRE(is_finite(af.weights()[k]));
  }
  std::printf("PASS\n");

  // Test 7: Block FFT with large amplitude complex
  std::printf("  block FFT large amplitude complex: ");
  {
    const std::size_t M = 64, N = 20000;
    adapt::Params p; p.mu = 0.3f; p.eps = 1e-2f;
    adapt::AdaptiveFIR<cf32> af(M, adapt::Algorithm::BLOCK_NLMS, p);

    std::vector<cf32> h(M, cf32(0, 0));
    h[0] = cf32(0.5f, 0.1f); h[10] = cf32(-0.1f, 0.05f);

    std::vector<cf32> x(N), d(N);
    float scale = 500.0f;
    for (std::size_t n = 0; n < N; ++n)
      x[n] = cf32(scale * gauss(rng), scale * gauss(rng));
    for (std::size_t n = 0; n < N; ++n) {
      cf32 acc(0, 0);
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) acc += std::conj(h[k]) * x[n - k];
      d[n] = acc;
    }

    af.process(adapt::Span<const cf32>(x.data(), N),
               adapt::Span<const cf32>(d.data(), N));

    for (std::size_t k = 0; k < M; ++k)
      REQUIRE(is_finite(af.weights()[k]));
  }
  std::printf("PASS\n");

  std::printf("All numerical stability tests passed!\n");
  return 0;
}
