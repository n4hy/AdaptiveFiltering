// Test LMS with complex signals - dedicated convergence test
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
  std::printf("Testing LMS complex convergence...\n");

  // Test 1: Complex LMS system identification
  std::printf("  complex LMS sysid M=16: ");
  {
    const std::size_t M = 16, N = 30000;
    std::mt19937 rng(42);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::normal_distribution<float> noise(0.0f, 0.01f);

    std::vector<cf32> h(M, cf32(0, 0));
    h[0] = cf32(0.6f, 0.1f);
    h[3] = cf32(-0.2f, 0.15f);
    h[7] = cf32(0.1f, -0.05f);
    h[12] = cf32(0.05f, 0.03f);

    std::vector<cf32> x(N), d(N);
    for (std::size_t n = 0; n < N; ++n)
      x[n] = cf32(gauss(rng), gauss(rng));
    for (std::size_t n = 0; n < N; ++n) {
      cf32 acc(0, 0);
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) acc += std::conj(h[k]) * x[n - k];
      d[n] = acc + cf32(noise(rng), noise(rng));
    }

    adapt::Params p; p.mu = 0.005f; p.eps = 1e-6f;
    adapt::AdaptiveFIR<cf32> af(M, adapt::Algorithm::LMS, p);
    af.process(adapt::Span<const cf32>(x.data(), N),
               adapt::Span<const cf32>(d.data(), N));

    float err = 0, ref = 0;
    for (std::size_t k = 0; k < M; ++k) {
      cf32 e = af.weights()[k] - h[k];
      err += std::norm(e);
      ref += std::norm(h[k]);
    }
    float nmse = err / (ref + 1e-12f);
    REQUIRE(nmse < 0.2f);
    std::printf("PASS (NMSE=%.4f)\n", nmse);
  }

  // Test 2: Complex NLMS with varying channel
  std::printf("  complex NLMS tracking: ");
  {
    const std::size_t M = 8, N = 20000;
    std::mt19937 rng(55);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::normal_distribution<float> noise(0.0f, 0.01f);

    // Time-varying channel: changes at midpoint
    std::vector<cf32> h1(M, cf32(0, 0));
    h1[0] = cf32(0.7f, 0.0f); h1[3] = cf32(-0.3f, 0.1f);

    std::vector<cf32> h2(M, cf32(0, 0));
    h2[0] = cf32(0.4f, -0.2f); h2[5] = cf32(0.2f, 0.15f);

    std::vector<cf32> x(N), d(N);
    for (std::size_t n = 0; n < N; ++n)
      x[n] = cf32(gauss(rng), gauss(rng));

    for (std::size_t n = 0; n < N; ++n) {
      auto& h = (n < N / 2) ? h1 : h2;
      cf32 acc(0, 0);
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) acc += std::conj(h[k]) * x[n - k];
      d[n] = acc + cf32(noise(rng), noise(rng));
    }

    adapt::Params p; p.mu = 0.7f; p.eps = 1e-3f;
    adapt::AdaptiveFIR<cf32> af(M, adapt::Algorithm::NLMS, p);
    af.process(adapt::Span<const cf32>(x.data(), N),
               adapt::Span<const cf32>(d.data(), N));

    // Should have tracked to h2
    float err = 0, ref = 0;
    for (std::size_t k = 0; k < M; ++k) {
      cf32 e = af.weights()[k] - h2[k];
      err += std::norm(e);
      ref += std::norm(h2[k]);
    }
    float nmse = err / (ref + 1e-12f);
    REQUIRE(nmse < 0.3f);
    std::printf("PASS (NMSE=%.4f tracking h2)\n", nmse);
  }

  // Test 3: Complex LMS output accuracy
  std::printf("  complex LMS output accuracy: ");
  {
    const std::size_t M = 4, N = 500;
    std::mt19937 rng(66);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    adapt::Params p; p.mu = 0.0f; // Frozen
    adapt::AdaptiveFIR<cf32> af(M, adapt::Algorithm::LMS, p);

    std::vector<cf32> w = {cf32(1, 0), cf32(0, 1), cf32(-1, 0), cf32(0, -1)};
    af.set_weights(w);

    std::vector<cf32> x(N), d(N, cf32(0, 0)), y(N);
    for (std::size_t n = 0; n < N; ++n)
      x[n] = cf32(gauss(rng), gauss(rng));

    af.process(adapt::Span<const cf32>(x.data(), N),
               adapt::Span<const cf32>(d.data(), N),
               adapt::Span<cf32>(y.data(), N));

    // Verify output matches manual convolution y[n] = sum conj(w[k]) * x[n-k]
    for (std::size_t n = 0; n < N; ++n) {
      cf32 expected(0, 0);
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) expected += std::conj(w[k]) * x[n - k];
      REQUIRE(std::abs(y[n] - expected) < 1e-5f);
    }
  }
  std::printf("PASS\n");

  std::printf("All complex LMS tests passed!\n");
  return 0;
}
