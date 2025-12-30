#include "adapt/adaptive_fir.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define REQUIRE(cond) do { if(!(cond)) { \
  std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); return 1; } } while(0)

static float mse(const std::vector<float>& a, const std::vector<float>& b) {
  float acc = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    float e = a[i] - b[i];
    acc += e * e;
  }
  return acc / (float)a.size();
}

int main() {
  const std::size_t M = 16;
  std::vector<float> h_true(M, 0.0f);
  h_true[0] = 0.6f; h_true[3] = -0.2f; h_true[7] = 0.15f; h_true[12] = 0.05f;

  const std::size_t N = 20000;
  std::mt19937 rng(123);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  std::normal_distribution<float> noise(0.0f, 0.01f);

  std::vector<float> x(N), d(N), y_ref(N, 0.0f);
  for (std::size_t n = 0; n < N; ++n) x[n] = gauss(rng);

  for (std::size_t n = 0; n < N; ++n) {
    float acc = 0.0f;
    for (std::size_t k = 0; k < M; ++k) if (n >= k) acc += h_true[k] * x[n - k];
    d[n] = acc + noise(rng);
    y_ref[n] = acc;
  }

  adapt::Params p;
  p.mu = 0.01f;
  p.eps = 1e-6f;

  adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::LMS, p);

  std::vector<float> y(N, 0.0f);
  af.process(adapt::Span<const float>(x.data(), x.size()),
             adapt::Span<const float>(d.data(), d.size()),
             adapt::Span<float>(y.data(), y.size()));

  const auto& w = af.weights();
  REQUIRE(w.size() == M);

  float err = 0.0f, ref = 0.0f;
  for (std::size_t i = 0; i < M; ++i) {
    float e = w[i] - h_true[i];
    err += e * e;
    ref += h_true[i] * h_true[i];
  }
  float nmse_w = err / (ref + 1e-9f);

  REQUIRE(nmse_w < 0.2f);
  REQUIRE(mse(y, y_ref) < 0.2f);

  return 0;
}
