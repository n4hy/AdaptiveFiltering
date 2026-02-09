// Test FFT overlap-save path correctness against time-domain for all data types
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
  std::printf("Testing FFT path correctness...\n");

  // Test 1: Float - FFT path (M=64) vs frozen weights convolution
  std::printf("  float M=64 FFT frozen convolution: ");
  {
    const std::size_t M = 64, N = 4096;
    std::mt19937 rng(7);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<float> w(M, 0.0f);
    w[0] = 0.5f; w[5] = -0.2f; w[20] = 0.1f; w[63] = 0.03f;

    std::vector<float> x(N), d(N, 0.0f), y_fft(N);
    for (std::size_t n = 0; n < N; ++n) x[n] = gauss(rng);

    // Expected output: y[n] = sum w[k] * x[n-k] (real, so conj(w) = w)
    std::vector<float> y_ref(N, 0.0f);
    for (std::size_t n = 0; n < N; ++n) {
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) y_ref[n] += w[k] * x[n - k];
    }

    adapt::Params p; p.mu = 0.0f;
    adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::BLOCK_LMS, p);
    af.set_weights(w);
    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N),
               adapt::Span<float>(y_fft.data(), N));

    float max_err = 0.0f;
    for (std::size_t n = 0; n < N; ++n) {
      float err = std::fabs(y_fft[n] - y_ref[n]);
      if (err > max_err) max_err = err;
    }
    REQUIRE(max_err < 1e-3f);
    std::printf("PASS (max_err=%.6f)\n", max_err);
  }

  // Test 2: Complex - FFT path (M=64) vs frozen weights convolution
  std::printf("  complex M=64 FFT frozen convolution: ");
  {
    const std::size_t M = 64, N = 4096;
    std::mt19937 rng(17);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<cf32> w(M, cf32(0, 0));
    w[0] = cf32(0.5f, -0.1f); w[5] = cf32(-0.2f, 0.05f); w[20] = cf32(0.1f, 0.0f);

    std::vector<cf32> x(N), d(N, cf32(0, 0)), y_fft(N);
    for (std::size_t n = 0; n < N; ++n) x[n] = cf32(gauss(rng), gauss(rng));

    // Expected output: y[n] = sum conj(w[k]) * x[n-k]
    std::vector<cf32> y_ref(N, cf32(0, 0));
    for (std::size_t n = 0; n < N; ++n) {
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) y_ref[n] += std::conj(w[k]) * x[n - k];
    }

    adapt::Params p; p.mu = 0.0f;
    adapt::AdaptiveFIR<cf32> af(M, adapt::Algorithm::BLOCK_LMS, p);
    af.set_weights(w);
    af.process(adapt::Span<const cf32>(x.data(), N),
               adapt::Span<const cf32>(d.data(), N),
               adapt::Span<cf32>(y_fft.data(), N));

    float max_err = 0.0f;
    for (std::size_t n = 0; n < N; ++n) {
      float err = std::abs(y_fft[n] - y_ref[n]);
      if (err > max_err) max_err = err;
    }
    REQUIRE(max_err < 1e-2f);
    std::printf("PASS (max_err=%.6f)\n", max_err);
  }

  // Test 3: M=128 - larger FFT
  std::printf("  float M=128 FFT frozen convolution: ");
  {
    const std::size_t M = 128, N = 8192;
    std::mt19937 rng(27);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<float> w(M, 0.0f);
    w[0] = 0.4f; w[10] = -0.15f; w[50] = 0.08f; w[127] = 0.02f;

    std::vector<float> x(N), d(N, 0.0f), y_fft(N);
    for (std::size_t n = 0; n < N; ++n) x[n] = gauss(rng);

    std::vector<float> y_ref(N, 0.0f);
    for (std::size_t n = 0; n < N; ++n) {
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) y_ref[n] += w[k] * x[n - k];
    }

    adapt::Params p; p.mu = 0.0f;
    adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::BLOCK_NLMS, p);
    af.set_weights(w);
    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N),
               adapt::Span<float>(y_fft.data(), N));

    float max_err = 0.0f;
    for (std::size_t n = 0; n < N; ++n) {
      float err = std::fabs(y_fft[n] - y_ref[n]);
      if (err > max_err) max_err = err;
    }
    REQUIRE(max_err < 1e-3f);
    std::printf("PASS (max_err=%.6f)\n", max_err);
  }

  // Test 4: Non-power-of-2 filter length (M=100)
  std::printf("  float M=100 FFT frozen convolution: ");
  {
    const std::size_t M = 100, N = 5000;
    std::mt19937 rng(37);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<float> w(M, 0.0f);
    w[0] = 0.5f; w[33] = -0.2f; w[66] = 0.1f; w[99] = 0.05f;

    std::vector<float> x(N), d(N, 0.0f), y_fft(N);
    for (std::size_t n = 0; n < N; ++n) x[n] = gauss(rng);

    std::vector<float> y_ref(N, 0.0f);
    for (std::size_t n = 0; n < N; ++n) {
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) y_ref[n] += w[k] * x[n - k];
    }

    adapt::Params p; p.mu = 0.0f;
    adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::BLOCK_LMS, p);
    af.set_weights(w);
    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N),
               adapt::Span<float>(y_fft.data(), N));

    float max_err = 0.0f;
    for (std::size_t n = 0; n < N; ++n) {
      float err = std::fabs(y_fft[n] - y_ref[n]);
      if (err > max_err) max_err = err;
    }
    REQUIRE(max_err < 1e-3f);
    std::printf("PASS (max_err=%.6f)\n", max_err);
  }

  // Test 5: Short data (N < Nfft, tests partial block handling)
  std::printf("  partial block (N < Nfft): ");
  {
    const std::size_t M = 64, N = 50;  // N < Nfft = ~128
    std::mt19937 rng(47);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<float> w(M, 0.0f);
    w[0] = 0.5f; w[10] = -0.2f;

    std::vector<float> x(N), d(N, 0.0f), y_fft(N);
    for (std::size_t n = 0; n < N; ++n) x[n] = gauss(rng);

    std::vector<float> y_ref(N, 0.0f);
    for (std::size_t n = 0; n < N; ++n) {
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) y_ref[n] += w[k] * x[n - k];
    }

    adapt::Params p; p.mu = 0.0f;
    adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::BLOCK_LMS, p);
    af.set_weights(w);
    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N),
               adapt::Span<float>(y_fft.data(), N));

    float max_err = 0.0f;
    for (std::size_t n = 0; n < N; ++n) {
      float err = std::fabs(y_fft[n] - y_ref[n]);
      if (err > max_err) max_err = err;
    }
    REQUIRE(max_err < 1e-3f);
    std::printf("PASS (max_err=%.6f)\n", max_err);
  }

  // Test 6: Multiple partial blocks
  std::printf("  multiple partial blocks: ");
  {
    const std::size_t M = 64;
    std::mt19937 rng(57);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<float> w(M, 0.0f);
    w[0] = 0.5f; w[15] = -0.3f; w[63] = 0.1f;

    adapt::Params p; p.mu = 0.0f;
    adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::BLOCK_NLMS, p);
    af.set_weights(w);

    // Process small chunks that don't align with FFT block size
    std::vector<float> all_x, all_y;
    std::size_t chunk_sizes[] = {10, 25, 3, 100, 7, 50, 1, 200};
    for (auto cs : chunk_sizes) {
      std::vector<float> x(cs), d(cs, 0.0f), y(cs);
      for (std::size_t i = 0; i < cs; ++i) x[i] = gauss(rng);
      af.process(adapt::Span<const float>(x.data(), cs),
                 adapt::Span<const float>(d.data(), cs),
                 adapt::Span<float>(y.data(), cs));
      for (auto v : x) all_x.push_back(v);
      for (auto v : y) all_y.push_back(v);
    }

    // Verify against reference convolution
    float max_err = 0.0f;
    for (std::size_t n = 0; n < all_x.size(); ++n) {
      float ref = 0.0f;
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) ref += w[k] * all_x[n - k];
      float err = std::fabs(all_y[n] - ref);
      if (err > max_err) max_err = err;
    }
    REQUIRE(max_err < 1e-3f);
    std::printf("PASS (max_err=%.6f)\n", max_err);
  }

  std::printf("All FFT path correctness tests passed!\n");
  return 0;
}
