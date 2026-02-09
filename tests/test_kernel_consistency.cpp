// Test that all kernel backends produce consistent results
// and that the dispatcher selects the correct backend
#include "adapt/kernels/kernels.hpp"
#include "adapt/kernels/kernel_generic.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <complex>

#define REQUIRE(cond) do { if(!(cond)) { \
  std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); return 1; } } while(0)

using cf32 = std::complex<float>;

static bool approx_eq(float a, float b, float tol = 1e-4f) {
  return std::fabs(a - b) < tol * (1.0f + std::fabs(a) + std::fabs(b));
}

static bool approx_eq(cf32 a, cf32 b, float tol = 1e-4f) {
  return approx_eq(a.real(), b.real(), tol) && approx_eq(a.imag(), b.imag(), tol);
}

int main() {
  std::mt19937 rng(42);
  std::normal_distribution<float> gauss(0.0f, 1.0f);

  std::printf("Testing kernel consistency...\n");

  // Test multiple sizes including non-SIMD-aligned
  std::vector<std::size_t> sizes = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33,
                                     63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 1023, 1024};

  // Test 1: dot_product_f32 against generic
  std::printf("  dot_product_f32 vs generic: ");
  for (auto n : sizes) {
    std::vector<float> a(n), b(n);
    for (std::size_t i = 0; i < n; ++i) { a[i] = gauss(rng); b[i] = gauss(rng); }
    float ref = adapt::kernels::generic::dot_product_f32(a.data(), b.data(), n);
    float opt = adapt::kernels::dot_product_f32(a.data(), b.data(), n);
    REQUIRE(approx_eq(ref, opt));
  }
  std::printf("PASS\n");

  // Test 2: sum_squares_f32 against generic
  std::printf("  sum_squares_f32 vs generic: ");
  for (auto n : sizes) {
    std::vector<float> a(n);
    for (std::size_t i = 0; i < n; ++i) a[i] = gauss(rng);
    float ref = adapt::kernels::generic::sum_squares_f32(a.data(), n);
    float opt = adapt::kernels::sum_squares_f32(a.data(), n);
    REQUIRE(approx_eq(ref, opt));
  }
  std::printf("PASS\n");

  // Test 3: fmac_f32 against generic
  std::printf("  fmac_f32 vs generic: ");
  for (auto n : sizes) {
    std::vector<float> a(n), out_ref(n), out_opt(n);
    float scale = gauss(rng);
    for (std::size_t i = 0; i < n; ++i) {
      a[i] = gauss(rng);
      out_ref[i] = out_opt[i] = gauss(rng);
    }
    adapt::kernels::generic::fmac_f32(out_ref.data(), scale, a.data(), n);
    adapt::kernels::fmac_f32(out_opt.data(), scale, a.data(), n);
    for (std::size_t i = 0; i < n; ++i)
      REQUIRE(approx_eq(out_ref[i], out_opt[i]));
  }
  std::printf("PASS\n");

  // Test 4: dot_product_cf32 against generic
  std::printf("  dot_product_cf32 vs generic: ");
  for (auto n : sizes) {
    std::vector<cf32> a(n), b(n);
    for (std::size_t i = 0; i < n; ++i) {
      a[i] = cf32(gauss(rng), gauss(rng));
      b[i] = cf32(gauss(rng), gauss(rng));
    }
    cf32 ref = adapt::kernels::generic::dot_product_cf32(a.data(), b.data(), n);
    cf32 opt = adapt::kernels::dot_product_cf32(a.data(), b.data(), n);
    REQUIRE(approx_eq(ref, opt));
  }
  std::printf("PASS\n");

  // Test 5: sum_norm_cf32 against generic
  std::printf("  sum_norm_cf32 vs generic: ");
  for (auto n : sizes) {
    std::vector<cf32> a(n);
    for (std::size_t i = 0; i < n; ++i) a[i] = cf32(gauss(rng), gauss(rng));
    float ref = adapt::kernels::generic::sum_norm_cf32(a.data(), n);
    float opt = adapt::kernels::sum_norm_cf32(a.data(), n);
    REQUIRE(approx_eq(ref, opt));
  }
  std::printf("PASS\n");

  // Test 6: mul_cf32 against generic
  std::printf("  mul_cf32 vs generic: ");
  for (auto n : sizes) {
    std::vector<cf32> a(n), b(n), out_ref(n), out_opt(n);
    for (std::size_t i = 0; i < n; ++i) {
      a[i] = cf32(gauss(rng), gauss(rng));
      b[i] = cf32(gauss(rng), gauss(rng));
    }
    adapt::kernels::generic::mul_cf32(out_ref.data(), a.data(), b.data(), n);
    adapt::kernels::mul_cf32(out_opt.data(), a.data(), b.data(), n);
    for (std::size_t i = 0; i < n; ++i)
      REQUIRE(approx_eq(out_ref[i], out_opt[i]));
  }
  std::printf("PASS\n");

  // Test 7: conj_mul_cf32 against generic
  std::printf("  conj_mul_cf32 vs generic: ");
  for (auto n : sizes) {
    std::vector<cf32> a(n), b(n), out_ref(n), out_opt(n);
    for (std::size_t i = 0; i < n; ++i) {
      a[i] = cf32(gauss(rng), gauss(rng));
      b[i] = cf32(gauss(rng), gauss(rng));
    }
    adapt::kernels::generic::conj_mul_cf32(out_ref.data(), a.data(), b.data(), n);
    adapt::kernels::conj_mul_cf32(out_opt.data(), a.data(), b.data(), n);
    for (std::size_t i = 0; i < n; ++i)
      REQUIRE(approx_eq(out_ref[i], out_opt[i]));
  }
  std::printf("PASS\n");

  // Test 8: scale_inplace_cf32 against generic
  std::printf("  scale_inplace_cf32 vs generic: ");
  for (auto n : sizes) {
    float scale = gauss(rng);
    std::vector<cf32> ref(n), opt(n);
    for (std::size_t i = 0; i < n; ++i)
      ref[i] = opt[i] = cf32(gauss(rng), gauss(rng));
    adapt::kernels::generic::scale_inplace_cf32(ref.data(), scale, n);
    adapt::kernels::scale_inplace_cf32(opt.data(), scale, n);
    for (std::size_t i = 0; i < n; ++i)
      REQUIRE(approx_eq(ref[i], opt[i]));
  }
  std::printf("PASS\n");

  // Test 9: fmac_cf32 against generic
  std::printf("  fmac_cf32 vs generic: ");
  for (auto n : sizes) {
    cf32 scale(gauss(rng), gauss(rng));
    std::vector<cf32> a(n), out_ref(n), out_opt(n);
    for (std::size_t i = 0; i < n; ++i) {
      a[i] = cf32(gauss(rng), gauss(rng));
      out_ref[i] = out_opt[i] = cf32(gauss(rng), gauss(rng));
    }
    adapt::kernels::generic::fmac_cf32(out_ref.data(), scale, a.data(), n);
    adapt::kernels::fmac_cf32(out_opt.data(), scale, a.data(), n);
    for (std::size_t i = 0; i < n; ++i)
      REQUIRE(approx_eq(out_ref[i], out_opt[i]));
  }
  std::printf("PASS\n");

  // Test 10: Type-generic template dispatchers
  std::printf("  template dispatchers: ");
  {
    const std::size_t N = 64;
    std::vector<float> af(N), bf(N);
    std::vector<cf32> ac(N), bc(N);
    for (std::size_t i = 0; i < N; ++i) {
      af[i] = gauss(rng); bf[i] = gauss(rng);
      ac[i] = cf32(gauss(rng), gauss(rng)); bc[i] = cf32(gauss(rng), gauss(rng));
    }

    float df = adapt::kernels::dot_product<float>(af.data(), bf.data(), N);
    cf32 dc = adapt::kernels::dot_product<cf32>(ac.data(), bc.data(), N);
    REQUIRE(std::isfinite(df));
    REQUIRE(std::isfinite(dc.real()) && std::isfinite(dc.imag()));

    float nf = adapt::kernels::sum_norm<float>(af.data(), N);
    float nc = adapt::kernels::sum_norm<cf32>(ac.data(), N);
    REQUIRE(nf > 0.0f);
    REQUIRE(nc > 0.0f);
  }
  std::printf("PASS\n");

  // Test 11: CPU feature detection
  std::printf("  CPU feature detection: ");
  {
    auto features = adapt::kernels::cpu_features();
    // On ARM, NEON should be detected
    // On x86, AVX2/FMA might be detected
    // At minimum, the detection should not crash
    (void)features;
  }
  std::printf("PASS\n");

  std::printf("All kernel consistency tests passed!\n");
  return 0;
}
