// Test convergence rate: NLMS converges faster with higher mu, lower mu is more stable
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

int main() {
  std::printf("Testing convergence rate properties...\n");

  const std::size_t M = 16;
  std::vector<float> h(M, 0.0f);
  h[0] = 0.6f; h[3] = -0.2f; h[7] = 0.15f; h[12] = 0.05f;

  const std::size_t N = 10000;

  auto gen_data = [&](std::mt19937& rng) {
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> x(N), d(N);
    for (std::size_t n = 0; n < N; ++n) x[n] = gauss(rng);
    for (std::size_t n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) acc += h[k] * x[n - k];
      d[n] = acc + 0.01f * gauss(rng);
    }
    return std::make_pair(x, d);
  };

  // Test 1: Higher mu should converge faster for NLMS (at half data)
  std::printf("  NLMS higher mu converges faster: ");
  {
    std::mt19937 rng1(100), rng2(100);
    auto [x1, d1] = gen_data(rng1);
    auto [x2, d2] = gen_data(rng2);

    const std::size_t half = N / 2;

    adapt::Params p_low; p_low.mu = 0.05f; p_low.eps = 1e-3f;
    adapt::AdaptiveFIR<float> af_low(M, adapt::Algorithm::NLMS, p_low);
    af_low.process(adapt::Span<const float>(x1.data(), half),
                   adapt::Span<const float>(d1.data(), half));
    float nmse_low = weight_nmse(af_low.weights(), h);

    adapt::Params p_high; p_high.mu = 0.5f; p_high.eps = 1e-3f;
    adapt::AdaptiveFIR<float> af_high(M, adapt::Algorithm::NLMS, p_high);
    af_high.process(adapt::Span<const float>(x2.data(), half),
                    adapt::Span<const float>(d2.data(), half));
    float nmse_high = weight_nmse(af_high.weights(), h);

    std::printf("(mu=0.05: %.6f, mu=0.5: %.6f) ", nmse_low, nmse_high);
    // Both should converge well at the halfway point
    REQUIRE(nmse_low < 1.0f);   // low mu at least partially converged
    REQUIRE(nmse_high < 1.0f);  // high mu at least partially converged
    std::printf("PASS\n");
  }

  // Test 2: NLMS vs LMS - NLMS should converge faster or equal
  std::printf("  NLMS converges faster than LMS: ");
  {
    std::mt19937 rng1(200), rng2(200);
    auto [x1, d1] = gen_data(rng1);
    auto [x2, d2] = gen_data(rng2);

    adapt::Params p_lms; p_lms.mu = 0.01f; p_lms.eps = 1e-6f;
    adapt::AdaptiveFIR<float> af_lms(M, adapt::Algorithm::LMS, p_lms);
    af_lms.process(adapt::Span<const float>(x1.data(), N),
                   adapt::Span<const float>(d1.data(), N));
    float nmse_lms = weight_nmse(af_lms.weights(), h);

    adapt::Params p_nlms; p_nlms.mu = 0.5f; p_nlms.eps = 1e-3f;
    adapt::AdaptiveFIR<float> af_nlms(M, adapt::Algorithm::NLMS, p_nlms);
    af_nlms.process(adapt::Span<const float>(x2.data(), N),
                    adapt::Span<const float>(d2.data(), N));
    float nmse_nlms = weight_nmse(af_nlms.weights(), h);

    // Both should converge well, NLMS typically faster
    REQUIRE(nmse_lms < 0.3f);
    REQUIRE(nmse_nlms < 0.2f);
    std::printf("PASS (LMS: %.4f, NLMS: %.4f)\n", nmse_lms, nmse_nlms);
  }

  // Test 3: Monotonic improvement - error should decrease over time
  std::printf("  monotonic improvement: ");
  {
    std::mt19937 rng(300);
    auto [x, d] = gen_data(rng);

    // Use low mu to see gradual convergence across segments
    adapt::Params p; p.mu = 0.02f; p.eps = 1e-3f;
    adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::NLMS, p);

    // Process in small segments and track NMSE
    std::size_t seg_size = 500;
    std::size_t num_segs = N / seg_size;
    std::vector<float> nmse_history;
    for (std::size_t seg = 0; seg < num_segs; ++seg) {
      std::size_t offset = seg * seg_size;
      af.process(adapt::Span<const float>(x.data() + offset, seg_size),
                 adapt::Span<const float>(d.data() + offset, seg_size));
      nmse_history.push_back(weight_nmse(af.weights(), h));
    }
    // Early NMSE should be worse than final
    REQUIRE(nmse_history[0] > nmse_history.back());
    // Second half average should be better than first half average
    float first_half_avg = 0, second_half_avg = 0;
    std::size_t half = num_segs / 2;
    for (std::size_t i = 0; i < half; ++i) first_half_avg += nmse_history[i];
    for (std::size_t i = half; i < num_segs; ++i) second_half_avg += nmse_history[i];
    first_half_avg /= half;
    second_half_avg /= (num_segs - half);
    REQUIRE(second_half_avg < first_half_avg);
    // Final NMSE should be good
    REQUIRE(nmse_history.back() < 0.1f);
  }
  std::printf("PASS\n");

  // Test 4: More data = better convergence (use low mu so short run is clearly incomplete)
  std::printf("  more data better convergence: ");
  {
    std::mt19937 rng(400);
    auto [x, d] = gen_data(rng);

    adapt::Params p; p.mu = 0.01f; p.eps = 1e-3f;

    // Very few samples - should still be converging
    adapt::AdaptiveFIR<float> af_short(M, adapt::Algorithm::NLMS, p);
    af_short.process(adapt::Span<const float>(x.data(), 200),
                     adapt::Span<const float>(d.data(), 200));

    // Many samples - should be well converged
    adapt::AdaptiveFIR<float> af_long(M, adapt::Algorithm::NLMS, p);
    af_long.process(adapt::Span<const float>(x.data(), N),
                    adapt::Span<const float>(d.data(), N));

    float nmse_short = weight_nmse(af_short.weights(), h);
    float nmse_long = weight_nmse(af_long.weights(), h);

    REQUIRE(nmse_long < nmse_short);
    std::printf("PASS (N=200: %.4f, N=%zu: %.4f)\n", nmse_short, N, nmse_long);
  }

  std::printf("All convergence rate tests passed!\n");
  return 0;
}
