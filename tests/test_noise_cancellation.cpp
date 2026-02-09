// Test realistic noise cancellation scenario
// Verifies that the filter can suppress correlated noise
#include "adapt/adaptive_fir.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <complex>
#include <numeric>

#define REQUIRE(cond) do { if(!(cond)) { \
  std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); return 1; } } while(0)

using cf32 = std::complex<float>;

static float rms(const std::vector<float>& v) {
  float s = 0.0f;
  for (auto x : v) s += x * x;
  return std::sqrt(s / v.size());
}

int main() {
  std::printf("Testing noise cancellation scenarios...\n");

  // Scenario 1: Classic ANC - remove noise from desired signal
  // Setup: d = s + n_correlated, x = n_reference
  // The filter should learn to predict n_correlated from n_reference
  // and subtract it, recovering s
  std::printf("  float ANC (correlated noise removal): ");
  {
    const std::size_t M = 32, N = 20000;
    std::mt19937 rng(42);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // True noise path from reference to primary
    std::vector<float> noise_path(M, 0.0f);
    noise_path[0] = 0.8f; noise_path[3] = -0.3f; noise_path[10] = 0.15f;

    std::vector<float> signal(N), noise_ref(N), noise_primary(N), d(N), x(N);

    // Generate clean signal (sine wave)
    for (std::size_t n = 0; n < N; ++n)
      signal[n] = 0.5f * std::sin(2.0f * 3.14159f * 440.0f * n / 8000.0f);

    // Generate noise reference
    for (std::size_t n = 0; n < N; ++n)
      noise_ref[n] = gauss(rng);

    // Filter noise through noise path to get correlated noise at primary
    for (std::size_t n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) acc += noise_path[k] * noise_ref[n - k];
      noise_primary[n] = acc;
    }

    // Primary input = signal + correlated noise
    for (std::size_t n = 0; n < N; ++n)
      d[n] = signal[n] + noise_primary[n];

    // Reference input = noise reference
    for (std::size_t n = 0; n < N; ++n)
      x[n] = noise_ref[n];

    adapt::Params p; p.mu = 0.5f; p.eps = 1e-3f;
    adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::NLMS, p);

    std::vector<float> y(N), error(N);
    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N),
               adapt::Span<float>(y.data(), N));

    // Error signal = d - y should approximate the clean signal
    for (std::size_t n = 0; n < N; ++n)
      error[n] = d[n] - y[n];

    // Measure SNR improvement
    // Before cancellation: SNR = rms(signal) / rms(noise_primary)
    float snr_before = rms(std::vector<float>(signal.begin() + N/2, signal.end())) /
                       (rms(std::vector<float>(noise_primary.begin() + N/2, noise_primary.end())) + 1e-12f);

    // After cancellation: residual noise = error - signal
    std::vector<float> residual(N/2);
    for (std::size_t n = N/2; n < N; ++n)
      residual[n - N/2] = error[n] - signal[n];

    float snr_after = rms(std::vector<float>(signal.begin() + N/2, signal.end())) /
                      (rms(residual) + 1e-12f);

    // SNR should improve significantly (at least 2x linear improvement)
    REQUIRE(snr_after > snr_before * 2.0f);
    std::printf("PASS (SNR: %.1f -> %.1f)\n",
                20.0f * std::log10(snr_before), 20.0f * std::log10(snr_after));
  }

  // Scenario 2: Complex noise cancellation
  std::printf("  complex ANC: ");
  {
    const std::size_t M = 64, N = 30000;
    std::mt19937 rng(99);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<cf32> noise_path(M, cf32(0, 0));
    noise_path[0] = cf32(0.7f, 0.1f);
    noise_path[5] = cf32(-0.2f, 0.15f);
    noise_path[15] = cf32(0.1f, -0.05f);

    std::vector<cf32> signal(N), noise_ref(N), noise_primary(N), d(N), x(N);

    for (std::size_t n = 0; n < N; ++n) {
      float phase = 2.0f * 3.14159f * 1000.0f * n / 48000.0f;
      signal[n] = cf32(0.3f * std::cos(phase), 0.3f * std::sin(phase));
    }

    for (std::size_t n = 0; n < N; ++n)
      noise_ref[n] = cf32(gauss(rng), gauss(rng));

    for (std::size_t n = 0; n < N; ++n) {
      cf32 acc(0, 0);
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) acc += std::conj(noise_path[k]) * noise_ref[n - k];
      noise_primary[n] = acc;
    }

    for (std::size_t n = 0; n < N; ++n) {
      d[n] = signal[n] + noise_primary[n];
      x[n] = noise_ref[n];
    }

    adapt::Params p; p.mu = 0.3f; p.eps = 1e-3f;
    adapt::AdaptiveFIR<cf32> af(M, adapt::Algorithm::BLOCK_NLMS, p);

    std::vector<cf32> y(N);
    af.process(adapt::Span<const cf32>(x.data(), N),
               adapt::Span<const cf32>(d.data(), N),
               adapt::Span<cf32>(y.data(), N));

    // Compute power of error signal in steady state
    float sig_power = 0, noise_power = 0;
    for (std::size_t n = N * 3 / 4; n < N; ++n) {
      cf32 error = d[n] - y[n];
      cf32 res = error - signal[n];
      sig_power += std::norm(signal[n]);
      noise_power += std::norm(res);
    }

    float snr_db = 10.0f * std::log10(sig_power / (noise_power + 1e-12f));
    REQUIRE(snr_db > 5.0f);  // At least 5dB improvement in steady state
    std::printf("PASS (steady-state SNR: %.1f dB)\n", snr_db);
  }

  // Scenario 3: System identification accuracy (echo cancellation style)
  std::printf("  echo cancellation scenario: ");
  {
    const std::size_t M = 128, N = 80000;
    std::mt19937 rng(77);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // Simulate room impulse response (exponentially decaying)
    std::vector<float> rir(M);
    for (std::size_t k = 0; k < M; ++k) {
      rir[k] = gauss(rng) * std::exp(-0.03f * k);
    }
    // Normalize
    float rir_energy = 0;
    for (auto v : rir) rir_energy += v * v;
    float rir_scale = 1.0f / std::sqrt(rir_energy);
    for (auto& v : rir) v *= rir_scale;

    std::vector<float> x(N), d(N);
    for (std::size_t n = 0; n < N; ++n) x[n] = gauss(rng);
    for (std::size_t n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (std::size_t k = 0; k < M; ++k)
        if (n >= k) acc += rir[k] * x[n - k];
      d[n] = acc + 0.001f * gauss(rng);  // Near-end noise
    }

    adapt::Params p; p.mu = 0.3f; p.eps = 1e-3f;
    adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::BLOCK_NLMS, p);

    std::vector<float> y(N);
    af.process(adapt::Span<const float>(x.data(), N),
               adapt::Span<const float>(d.data(), N),
               adapt::Span<float>(y.data(), N));

    // ERLE (Echo Return Loss Enhancement) in last quarter
    float echo_power = 0, residual_power = 0;
    for (std::size_t n = N * 3 / 4; n < N; ++n) {
      echo_power += d[n] * d[n];
      float residual = d[n] - y[n];
      residual_power += residual * residual;
    }

    float erle_db = 10.0f * std::log10(echo_power / (residual_power + 1e-12f));
    REQUIRE(erle_db > 10.0f);  // At least 10dB ERLE
    std::printf("PASS (ERLE: %.1f dB)\n", erle_db);
  }

  std::printf("All noise cancellation tests passed!\n");
  return 0;
}
