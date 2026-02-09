// Test large filter lengths (256, 512) with FFT-based block algorithms
#include "adapt/adaptive_fir.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <complex>

#define REQUIRE(cond) do { if(!(cond)) { \
  std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); return 1; } } while(0)

using cf32 = std::complex<float>;

static float weight_nmse_f(const std::vector<float>& w, const std::vector<float>& h) {
  float err = 0.0f, ref = 0.0f;
  for (std::size_t i = 0; i < w.size(); ++i) {
    float e = w[i] - h[i];
    err += e * e;
    ref += h[i] * h[i];
  }
  return err / (ref + 1e-12f);
}

static float weight_nmse_c(const std::vector<cf32>& w, const std::vector<cf32>& h) {
  float err = 0.0f, ref = 0.0f;
  for (std::size_t i = 0; i < w.size(); ++i) {
    cf32 e = w[i] - h[i];
    err += std::norm(e);
    ref += std::norm(h[i]);
  }
  return err / (ref + 1e-12f);
}

int main() {
  std::printf("Testing large filters...\n");

  // Test 1: M=256 float BLOCK_NLMS
  std::printf("  M=256 float BLOCK_NLMS: ");
  {
    const std::size_t M = 256;
    const std::size_t N = 100000;
    std::mt19937 rng(99);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::normal_distribution<float> noise(0.0f, 0.01f);

    std::vector<float> h(M, 0.0f);
    // Sparse filter with known taps
    h[0] = 0.5f; h[10] = -0.2f; h[50] = 0.15f;
    h[100] = -0.1f; h[200] = 0.05f; h[255] = 0.03f;

    std::vector<float> x(N), d(N);
    for (std::size_t n = 0; n < N; ++n) x[n] = gauss(rng);
    for (std::size_t n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) acc += h[k] * x[n - k];
      d[n] = acc + noise(rng);
    }

    adapt::Params p; p.mu = 0.3f; p.eps = 1e-3f;
    adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::BLOCK_NLMS, p);
    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N));

    float nmse = weight_nmse_f(af.weights(), h);
    REQUIRE(nmse < 0.4f);
    std::printf("PASS (NMSE=%.4f)\n", nmse);
  }

  // Test 2: M=256 complex BLOCK_NLMS
  std::printf("  M=256 complex BLOCK_NLMS: ");
  {
    const std::size_t M = 256;
    const std::size_t N = 120000;
    std::mt19937 rng(88);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::normal_distribution<float> noise(0.0f, 0.01f);

    std::vector<cf32> h(M, cf32(0, 0));
    h[0] = cf32(0.5f, 0.1f); h[15] = cf32(-0.2f, 0.05f);
    h[64] = cf32(0.1f, -0.03f); h[128] = cf32(0.05f, 0.02f);

    std::vector<cf32> x(N), d(N);
    for (std::size_t n = 0; n < N; ++n)
      x[n] = cf32(gauss(rng), gauss(rng));
    for (std::size_t n = 0; n < N; ++n) {
      cf32 acc(0, 0);
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) acc += std::conj(h[k]) * x[n - k];
      d[n] = acc + cf32(noise(rng), noise(rng));
    }

    adapt::Params p; p.mu = 0.3f; p.eps = 1e-3f;
    adapt::AdaptiveFIR<cf32> af(M, adapt::Algorithm::BLOCK_NLMS, p);
    af.process(adapt::Span<const cf32>(x.data(), N),
               adapt::Span<const cf32>(d.data(), N));

    float nmse = weight_nmse_c(af.weights(), h);
    REQUIRE(nmse < 0.4f);
    std::printf("PASS (NMSE=%.4f)\n", nmse);
  }

  // Test 3: M=512 float BLOCK_NLMS
  std::printf("  M=512 float BLOCK_NLMS: ");
  {
    const std::size_t M = 512;
    const std::size_t N = 200000;
    std::mt19937 rng(77);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::normal_distribution<float> noise(0.0f, 0.01f);

    std::vector<float> h(M, 0.0f);
    h[0] = 0.5f; h[50] = -0.15f; h[200] = 0.1f; h[400] = -0.05f;

    std::vector<float> x(N), d(N);
    for (std::size_t n = 0; n < N; ++n) x[n] = gauss(rng);
    for (std::size_t n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) acc += h[k] * x[n - k];
      d[n] = acc + noise(rng);
    }

    adapt::Params p; p.mu = 0.3f; p.eps = 1e-3f;
    adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::BLOCK_NLMS, p);
    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N));

    float nmse = weight_nmse_f(af.weights(), h);
    REQUIRE(nmse < 0.5f);
    std::printf("PASS (NMSE=%.4f)\n", nmse);
  }

  std::printf("All large filter tests passed!\n");
  return 0;
}
