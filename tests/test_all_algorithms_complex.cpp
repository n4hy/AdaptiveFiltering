// Test all 4 algorithms with complex type converge on system identification
#include "adapt/adaptive_fir.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <complex>

#define REQUIRE(cond) do { if(!(cond)) { \
  std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); return 1; } } while(0)

using cf32 = std::complex<float>;

static float weight_nmse(const std::vector<cf32>& w, const std::vector<cf32>& h) {
  float err = 0.0f, ref = 0.0f;
  for (std::size_t i = 0; i < w.size(); ++i) {
    cf32 e = w[i] - h[i];
    err += std::norm(e);
    ref += std::norm(h[i]);
  }
  return err / (ref + 1e-12f);
}

struct TestCase {
  const char* name;
  adapt::Algorithm alg;
  std::size_t M;
  float mu;
  float eps;
  float nmse_threshold;
  std::size_t N;
};

int main() {
  std::printf("Testing all algorithms (complex)...\n");

  TestCase cases[] = {
    {"LMS M=8",         adapt::Algorithm::LMS,        8,  0.01f,  1e-6f, 0.20f, 20000},
    {"LMS M=16",        adapt::Algorithm::LMS,       16,  0.005f, 1e-6f, 0.25f, 30000},
    {"NLMS M=8",        adapt::Algorithm::NLMS,       8,  0.5f,   1e-3f, 0.15f, 15000},
    {"NLMS M=16",       adapt::Algorithm::NLMS,      16,  0.5f,   1e-3f, 0.20f, 20000},
    {"NLMS M=32",       adapt::Algorithm::NLMS,      32,  0.5f,   1e-3f, 0.25f, 25000},
    {"BLOCK_LMS M=16",  adapt::Algorithm::BLOCK_LMS, 16,  0.003f, 1e-6f, 0.30f, 30000},
    {"BLOCK_LMS M=64",  adapt::Algorithm::BLOCK_LMS, 64,  0.002f, 1e-6f, 0.35f, 50000},
    {"BLOCK_NLMS M=16", adapt::Algorithm::BLOCK_NLMS,16,  0.3f,   1e-3f, 0.25f, 25000},
    {"BLOCK_NLMS M=64", adapt::Algorithm::BLOCK_NLMS,64,  0.3f,   1e-3f, 0.30f, 50000},
    {"BLOCK_NLMS M=96", adapt::Algorithm::BLOCK_NLMS,96,  0.4f,   1e-3f, 0.35f, 60000},
  };

  for (auto& tc : cases) {
    std::printf("  %s: ", tc.name);

    std::mt19937 rng(54321);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::normal_distribution<float> noise(0.0f, 0.01f);

    std::vector<cf32> h(tc.M, cf32(0, 0));
    h[0] = cf32(0.55f, 0.15f);
    if (tc.M > 5)  h[5]  = cf32(-0.20f, 0.05f);
    if (tc.M > 15) h[tc.M / 3] = cf32(0.12f, -0.03f);
    if (tc.M > 40) h[tc.M * 2 / 3] = cf32(0.05f, 0.02f);

    const std::size_t N = tc.N;
    std::vector<cf32> x(N), d(N);
    for (std::size_t n = 0; n < N; ++n)
      x[n] = cf32(gauss(rng), gauss(rng));

    for (std::size_t n = 0; n < N; ++n) {
      cf32 acc(0, 0);
      for (std::size_t k = 0; k < tc.M; ++k)
        if (n >= k) acc += std::conj(h[k]) * x[n - k];
      d[n] = acc + cf32(noise(rng), noise(rng));
    }

    adapt::Params p;
    p.mu = tc.mu;
    p.eps = tc.eps;

    adapt::AdaptiveFIR<cf32> af(tc.M, tc.alg, p);
    af.process(adapt::Span<const cf32>(x.data(), N),
               adapt::Span<const cf32>(d.data(), N));

    float nmse = weight_nmse(af.weights(), h);
    REQUIRE(nmse < tc.nmse_threshold);
    std::printf("PASS (NMSE=%.4f < %.2f)\n", nmse, tc.nmse_threshold);
  }

  std::printf("All complex algorithm tests passed!\n");
  return 0;
}
