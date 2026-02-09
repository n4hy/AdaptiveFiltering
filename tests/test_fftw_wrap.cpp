// Test FFTW wrapper: forward/inverse roundtrip, Parseval's theorem, known transforms
#include "adapt/fftw_wrap.hpp"
#include <cmath>
#include <cstdio>
#include <complex>
#include <vector>
#include <random>

#define REQUIRE(cond) do { if(!(cond)) { \
  std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); return 1; } } while(0)

using cplx = std::complex<float>;

static bool approx_eq(float a, float b, float tol = 1e-4f) {
  return std::fabs(a - b) < tol * (1.0f + std::fabs(a) + std::fabs(b));
}

static bool approx_eq(cplx a, cplx b, float tol = 1e-4f) {
  return approx_eq(a.real(), b.real(), tol) && approx_eq(a.imag(), b.imag(), tol);
}

int main() {
  std::printf("Testing FFTW wrapper...\n");

  // Test 1: Forward-inverse roundtrip
  std::printf("  forward-inverse roundtrip: ");
  {
    const std::size_t N = 256;
    adapt::FFTWPlanC plan(N);
    std::mt19937 rng(42);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<cplx> data(N), orig(N);
    for (std::size_t i = 0; i < N; ++i) {
      data[i] = orig[i] = cplx(gauss(rng), gauss(rng));
    }

    plan.forward(data.data());
    plan.inverse(data.data());

    // Scale by 1/N
    for (auto& v : data) v /= static_cast<float>(N);

    for (std::size_t i = 0; i < N; ++i)
      REQUIRE(approx_eq(data[i], orig[i]));
  }
  std::printf("PASS\n");

  // Test 2: Parseval's theorem: sum|x|^2 = (1/N) sum|X|^2
  std::printf("  Parseval's theorem: ");
  {
    const std::size_t N = 512;
    adapt::FFTWPlanC plan(N);
    std::mt19937 rng(77);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<cplx> data(N);
    float time_energy = 0.0f;
    for (std::size_t i = 0; i < N; ++i) {
      data[i] = cplx(gauss(rng), gauss(rng));
      time_energy += std::norm(data[i]);
    }

    plan.forward(data.data());

    float freq_energy = 0.0f;
    for (std::size_t i = 0; i < N; ++i)
      freq_energy += std::norm(data[i]);
    freq_energy /= static_cast<float>(N);

    REQUIRE(approx_eq(time_energy, freq_energy, 1e-3f));
  }
  std::printf("PASS\n");

  // Test 3: Known DFT of DC signal
  std::printf("  DC signal DFT: ");
  {
    const std::size_t N = 64;
    adapt::FFTWPlanC plan(N);

    std::vector<cplx> data(N, cplx(1.0f, 0.0f));
    plan.forward(data.data());

    // X[0] should be N, all others should be 0
    REQUIRE(approx_eq(data[0], cplx(static_cast<float>(N), 0.0f)));
    for (std::size_t k = 1; k < N; ++k)
      REQUIRE(std::abs(data[k]) < 1e-4f);
  }
  std::printf("PASS\n");

  // Test 4: Known DFT of single frequency
  std::printf("  single frequency DFT: ");
  {
    const std::size_t N = 128;
    adapt::FFTWPlanC plan(N);

    const std::size_t freq_bin = 10;
    std::vector<cplx> data(N);
    for (std::size_t n = 0; n < N; ++n) {
      float phase = 2.0f * 3.14159265f * freq_bin * n / static_cast<float>(N);
      data[n] = cplx(std::cos(phase), std::sin(phase));
    }
    plan.forward(data.data());

    // Only bin 10 should have significant energy
    REQUIRE(std::abs(data[freq_bin]) > N * 0.9f);
    for (std::size_t k = 0; k < N; ++k) {
      if (k != freq_bin) REQUIRE(std::abs(data[k]) < 1.0f);
    }
  }
  std::printf("PASS\n");

  // Test 5: Various FFT sizes
  std::printf("  various FFT sizes: ");
  {
    std::size_t sizes[] = {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};
    for (auto N : sizes) {
      adapt::FFTWPlanC plan(N);
      std::vector<cplx> data(N, cplx(1.0f, 0.0f));
      plan.forward(data.data());
      REQUIRE(approx_eq(data[0].real(), static_cast<float>(N), 1e-3f));
    }
  }
  std::printf("PASS\n");

  // Test 6: Non-power-of-2 size (smooth number)
  std::printf("  non-power-of-2 size: ");
  {
    const std::size_t N = 300; // 300 = 2^2 * 3 * 5^2
    adapt::FFTWPlanC plan(N);

    std::mt19937 rng(88);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<cplx> data(N), orig(N);
    for (std::size_t i = 0; i < N; ++i)
      data[i] = orig[i] = cplx(gauss(rng), gauss(rng));

    plan.forward(data.data());
    plan.inverse(data.data());
    for (auto& v : data) v /= static_cast<float>(N);

    for (std::size_t i = 0; i < N; ++i)
      REQUIRE(approx_eq(data[i], orig[i], 1e-3f));
  }
  std::printf("PASS\n");

  // Test 7: Move semantics
  std::printf("  move semantics: ");
  {
    adapt::FFTWPlanC plan1(64);
    adapt::FFTWPlanC plan2 = std::move(plan1);

    std::vector<cplx> data(64, cplx(1.0f, 0.0f));
    plan2.forward(data.data());
    REQUIRE(approx_eq(data[0].real(), 64.0f, 1e-3f));

    // Move assignment
    adapt::FFTWPlanC plan3(128);
    plan3 = std::move(plan2);
    std::vector<cplx> data2(64, cplx(1.0f, 0.0f));
    plan3.forward(data2.data());
    REQUIRE(approx_eq(data2[0].real(), 64.0f, 1e-3f));
  }
  std::printf("PASS\n");

  std::printf("All FFTW wrapper tests passed!\n");
  return 0;
}
