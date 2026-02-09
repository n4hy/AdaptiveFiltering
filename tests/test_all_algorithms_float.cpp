// Test all 4 algorithms with float type converge on system identification
#include "adapt/adaptive_fir.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define REQUIRE(cond) do { if(!(cond)) { \
  std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); return 1; } } while(0)

static float weight_nmse(const std::vector<float>& w, const std::vector<float>& h) {
  float err = 0.0f, ref = 0.0f;
  for (std::size_t i = 0; i < w.size(); ++i) {
    float e = w[i] - h[i];
    err += e * e;
    ref += h[i] * h[i];
  }
  return err / (ref + 1e-12f);
}

static void gen_sysid_data(const std::vector<float>& h, std::size_t N,
                            std::vector<float>& x, std::vector<float>& d,
                            std::mt19937& rng, float noise_std) {
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  std::normal_distribution<float> noise(0.0f, noise_std);
  x.resize(N);
  d.resize(N);
  for (std::size_t n = 0; n < N; ++n) x[n] = gauss(rng);
  for (std::size_t n = 0; n < N; ++n) {
    float acc = 0.0f;
    for (std::size_t k = 0; k < h.size(); ++k)
      if (n >= k) acc += h[k] * x[n - k];
    d[n] = acc + noise(rng);
  }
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
  std::printf("Testing all algorithms (float)...\n");

  // Various filter lengths and algorithms
  TestCase cases[] = {
    {"LMS M=8",         adapt::Algorithm::LMS,        8,  0.02f,  1e-6f, 0.15f, 15000},
    {"LMS M=16",        adapt::Algorithm::LMS,       16,  0.01f,  1e-6f, 0.20f, 20000},
    {"NLMS M=8",        adapt::Algorithm::NLMS,       8,  0.5f,   1e-3f, 0.10f, 10000},
    {"NLMS M=16",       adapt::Algorithm::NLMS,      16,  0.5f,   1e-3f, 0.15f, 15000},
    {"NLMS M=32",       adapt::Algorithm::NLMS,      32,  0.5f,   1e-3f, 0.20f, 20000},
    {"BLOCK_LMS M=16",  adapt::Algorithm::BLOCK_LMS, 16,  0.005f, 1e-6f, 0.25f, 25000},
    {"BLOCK_LMS M=32",  adapt::Algorithm::BLOCK_LMS, 32,  0.005f, 1e-6f, 0.30f, 30000},
    {"BLOCK_NLMS M=16", adapt::Algorithm::BLOCK_NLMS,16,  0.3f,   1e-3f, 0.20f, 20000},
    {"BLOCK_NLMS M=32", adapt::Algorithm::BLOCK_NLMS,32,  0.3f,   1e-3f, 0.25f, 25000},
    {"BLOCK_LMS M=64",  adapt::Algorithm::BLOCK_LMS, 64,  0.002f, 1e-6f, 0.35f, 40000},
    {"BLOCK_NLMS M=64", adapt::Algorithm::BLOCK_NLMS,64,  0.3f,   1e-3f, 0.30f, 40000},
    {"BLOCK_NLMS M=128",adapt::Algorithm::BLOCK_NLMS,128, 0.3f,   1e-3f, 0.35f, 60000},
  };

  for (auto& tc : cases) {
    std::printf("  %s: ", tc.name);

    std::mt19937 rng(12345);
    std::vector<float> h(tc.M, 0.0f);
    // Sparse filter with 4 non-zero taps
    h[0] = 0.6f;
    if (tc.M > 3) h[3] = -0.2f;
    if (tc.M > 10) h[tc.M / 3] = 0.15f;
    if (tc.M > 20) h[tc.M * 2 / 3] = 0.05f;

    std::vector<float> x, d;
    gen_sysid_data(h, tc.N, x, d, rng, 0.01f);

    adapt::Params p;
    p.mu = tc.mu;
    p.eps = tc.eps;

    adapt::AdaptiveFIR<float> af(tc.M, tc.alg, p);
    af.process(adapt::Span<const float>(x.data(), x.size()),
               adapt::Span<const float>(d.data(), d.size()));

    float nmse = weight_nmse(af.weights(), h);
    REQUIRE(nmse < tc.nmse_threshold);
    std::printf("PASS (NMSE=%.4f < %.2f)\n", nmse, tc.nmse_threshold);
  }

  std::printf("All float algorithm tests passed!\n");
  return 0;
}
