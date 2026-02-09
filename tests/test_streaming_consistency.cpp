// Test that processing in chunks gives identical results to monolithic processing
#include "adapt/adaptive_fir.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <complex>

#define REQUIRE(cond) do { if(!(cond)) { \
  std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); return 1; } } while(0)

using cf32 = std::complex<float>;

static bool feq(float a, float b, float tol = 1e-5f) {
  return std::fabs(a - b) < tol * (1.0f + std::fabs(a) + std::fabs(b));
}

template <typename T>
static bool test_streaming(adapt::Algorithm alg, std::size_t M, std::size_t N,
                           std::size_t chunk_size, float mu, float eps) {
  std::mt19937 rng1(42), rng2(42);
  std::normal_distribution<float> gauss(0.0f, 1.0f);

  std::vector<T> x(N), d(N);
  if constexpr (std::is_same_v<T, float>) {
    for (std::size_t n = 0; n < N; ++n) {
      x[n] = gauss(rng1);
      d[n] = gauss(rng1);
    }
  } else {
    for (std::size_t n = 0; n < N; ++n) {
      x[n] = T(gauss(rng1), gauss(rng1));
      d[n] = T(gauss(rng1), gauss(rng1));
    }
  }

  adapt::Params p; p.mu = mu; p.eps = eps;

  // Monolithic processing
  adapt::AdaptiveFIR<T> af_mono(M, alg, p);
  std::vector<T> y_mono(N);
  af_mono.process(adapt::Span<const T>(x.data(), N),
                  adapt::Span<const T>(d.data(), N),
                  adapt::Span<T>(y_mono.data(), N));

  // Chunked processing
  adapt::AdaptiveFIR<T> af_chunk(M, alg, p);
  std::vector<T> y_chunk(N);
  std::size_t idx = 0;
  while (idx < N) {
    std::size_t L = std::min(chunk_size, N - idx);
    af_chunk.process(adapt::Span<const T>(x.data() + idx, L),
                     adapt::Span<const T>(d.data() + idx, L),
                     adapt::Span<T>(y_chunk.data() + idx, L));
    idx += L;
  }

  // Compare outputs
  float max_err = 0.0f;
  for (std::size_t n = 0; n < N; ++n) {
    float err;
    if constexpr (std::is_same_v<T, float>) {
      err = std::fabs(y_mono[n] - y_chunk[n]);
    } else {
      err = std::abs(y_mono[n] - y_chunk[n]);
    }
    if (err > max_err) max_err = err;
  }

  // Compare final weights
  float w_err = 0.0f;
  for (std::size_t k = 0; k < M; ++k) {
    float e;
    if constexpr (std::is_same_v<T, float>) {
      e = std::fabs(af_mono.weights()[k] - af_chunk.weights()[k]);
    } else {
      e = std::abs(af_mono.weights()[k] - af_chunk.weights()[k]);
    }
    if (e > w_err) w_err = e;
  }

  // For sample-wise algorithms, results should be bit-identical
  // For block algorithms, small numerical differences are acceptable
  float tol = 1e-4f;
  return (max_err < tol && w_err < tol);
}

int main() {
  std::printf("Testing streaming consistency...\n");

  // LMS (sample-wise) with various chunk sizes
  std::printf("  LMS float chunk=1: ");
  REQUIRE(test_streaming<float>(adapt::Algorithm::LMS, 16, 500, 1, 0.01f, 1e-6f));
  std::printf("PASS\n");

  std::printf("  LMS float chunk=7: ");
  REQUIRE(test_streaming<float>(adapt::Algorithm::LMS, 16, 500, 7, 0.01f, 1e-6f));
  std::printf("PASS\n");

  std::printf("  LMS float chunk=50: ");
  REQUIRE(test_streaming<float>(adapt::Algorithm::LMS, 16, 500, 50, 0.01f, 1e-6f));
  std::printf("PASS\n");

  std::printf("  NLMS float chunk=1: ");
  REQUIRE(test_streaming<float>(adapt::Algorithm::NLMS, 16, 500, 1, 0.5f, 1e-3f));
  std::printf("PASS\n");

  std::printf("  NLMS float chunk=13: ");
  REQUIRE(test_streaming<float>(adapt::Algorithm::NLMS, 16, 500, 13, 0.5f, 1e-3f));
  std::printf("PASS\n");

  // Complex LMS
  std::printf("  LMS complex chunk=1: ");
  REQUIRE(test_streaming<cf32>(adapt::Algorithm::LMS, 8, 300, 1, 0.01f, 1e-6f));
  std::printf("PASS\n");

  std::printf("  NLMS complex chunk=11: ");
  REQUIRE(test_streaming<cf32>(adapt::Algorithm::NLMS, 8, 300, 11, 0.5f, 1e-3f));
  std::printf("PASS\n");

  // Block algorithms - test that different chunk sizes give same final convergence
  // (exact match not guaranteed for block algs since block boundaries differ)
  std::printf("  BLOCK_NLMS float chunk=100 vs 500: ");
  {
    // Here we test that chunked processing converges similarly
    const std::size_t M = 64, N = 5000;
    std::mt19937 rng(42);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<float> x(N), d(N);
    std::vector<float> h(M, 0.0f);
    h[0] = 0.5f; h[10] = -0.2f; h[30] = 0.1f;
    for (std::size_t n = 0; n < N; ++n) x[n] = gauss(rng);
    for (std::size_t n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) acc += h[k] * x[n - k];
      d[n] = acc;
    }

    adapt::Params p; p.mu = 0.3f; p.eps = 1e-3f;

    // Process in 100-sample chunks
    adapt::AdaptiveFIR<float> af1(M, adapt::Algorithm::BLOCK_NLMS, p);
    std::size_t idx = 0;
    while (idx < N) {
      std::size_t L = std::min<std::size_t>(100, N - idx);
      af1.process(adapt::Span<const float>(x.data() + idx, L),
                  adapt::Span<const float>(d.data() + idx, L));
      idx += L;
    }

    // Process in 500-sample chunks
    adapt::AdaptiveFIR<float> af2(M, adapt::Algorithm::BLOCK_NLMS, p);
    idx = 0;
    while (idx < N) {
      std::size_t L = std::min<std::size_t>(500, N - idx);
      af2.process(adapt::Span<const float>(x.data() + idx, L),
                  adapt::Span<const float>(d.data() + idx, L));
      idx += L;
    }

    // Both should converge to similar weights (not identical due to different block boundaries)
    float err1 = 0, err2 = 0, ref = 0;
    for (std::size_t k = 0; k < M; ++k) {
      float e1 = af1.weights()[k] - h[k];
      float e2 = af2.weights()[k] - h[k];
      err1 += e1 * e1;
      err2 += e2 * e2;
      ref += h[k] * h[k];
    }
    float nmse1 = err1 / (ref + 1e-9f);
    float nmse2 = err2 / (ref + 1e-9f);
    // Both should have converged
    REQUIRE(nmse1 < 0.5f);
    REQUIRE(nmse2 < 0.5f);
  }
  std::printf("PASS\n");

  std::printf("All streaming consistency tests passed!\n");
  return 0;
}
