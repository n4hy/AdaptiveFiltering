#include "adapt/kernels/kernels.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <complex>

#define REQUIRE(cond) do { if(!(cond)) { \
  std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); return 1; } } while(0)

using cf32 = std::complex<float>;

// Tolerance for floating point comparisons
constexpr float TOL = 1e-5f;

static bool approx_eq(float a, float b, float tol = TOL) {
  return std::fabs(a - b) < tol * (1.0f + std::fabs(a) + std::fabs(b));
}

static bool approx_eq(cf32 a, cf32 b, float tol = TOL) {
  return approx_eq(a.real(), b.real(), tol) && approx_eq(a.imag(), b.imag(), tol);
}

// Reference implementations for validation
namespace ref {

float dot_product_f32(const float* a, const float* b, std::size_t n) {
  float acc = 0.0f;
  for (std::size_t i = 0; i < n; ++i) acc += a[i] * b[i];
  return acc;
}

cf32 dot_product_cf32(const cf32* a, const cf32* b, std::size_t n) {
  cf32 acc{0.0f, 0.0f};
  for (std::size_t i = 0; i < n; ++i) acc += std::conj(a[i]) * b[i];
  return acc;
}

float sum_squares_f32(const float* a, std::size_t n) {
  float acc = 0.0f;
  for (std::size_t i = 0; i < n; ++i) acc += a[i] * a[i];
  return acc;
}

float sum_norm_cf32(const cf32* a, std::size_t n) {
  float acc = 0.0f;
  for (std::size_t i = 0; i < n; ++i) acc += std::norm(a[i]);
  return acc;
}

void fmac_f32(float* out, float scale, const float* a, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) out[i] += scale * a[i];
}

void mul_cf32(cf32* out, const cf32* a, const cf32* b, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) out[i] = a[i] * b[i];
}

void conj_mul_cf32(cf32* out, const cf32* a, const cf32* b, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) out[i] = std::conj(a[i]) * b[i];
}

} // namespace ref

int main() {
  std::mt19937 rng(42);
  std::normal_distribution<float> gauss(0.0f, 1.0f);

  // Test sizes: small (scalar fallback), medium, large (full SIMD)
  std::vector<std::size_t> sizes = {1, 3, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 1024};

  std::printf("Testing SIMD kernels...\n");

  // Test real dot product
  std::printf("  dot_product_f32: ");
  for (std::size_t n : sizes) {
    std::vector<float> a(n), b(n);
    for (std::size_t i = 0; i < n; ++i) {
      a[i] = gauss(rng);
      b[i] = gauss(rng);
    }

    float ref_result = ref::dot_product_f32(a.data(), b.data(), n);
    float simd_result = adapt::kernels::dot_product_f32(a.data(), b.data(), n);

    REQUIRE(approx_eq(ref_result, simd_result));
  }
  std::printf("PASS\n");

  // Test complex dot product
  std::printf("  dot_product_cf32: ");
  for (std::size_t n : sizes) {
    std::vector<cf32> a(n), b(n);
    for (std::size_t i = 0; i < n; ++i) {
      a[i] = cf32{gauss(rng), gauss(rng)};
      b[i] = cf32{gauss(rng), gauss(rng)};
    }

    cf32 ref_result = ref::dot_product_cf32(a.data(), b.data(), n);
    cf32 simd_result = adapt::kernels::dot_product_cf32(a.data(), b.data(), n);

    REQUIRE(approx_eq(ref_result, simd_result));
  }
  std::printf("PASS\n");

  // Test sum of squares
  std::printf("  sum_squares_f32: ");
  for (std::size_t n : sizes) {
    std::vector<float> a(n);
    for (std::size_t i = 0; i < n; ++i) a[i] = gauss(rng);

    float ref_result = ref::sum_squares_f32(a.data(), n);
    float simd_result = adapt::kernels::sum_squares_f32(a.data(), n);

    REQUIRE(approx_eq(ref_result, simd_result));
  }
  std::printf("PASS\n");

  // Test sum of norms (complex)
  std::printf("  sum_norm_cf32: ");
  for (std::size_t n : sizes) {
    std::vector<cf32> a(n);
    for (std::size_t i = 0; i < n; ++i) a[i] = cf32{gauss(rng), gauss(rng)};

    float ref_result = ref::sum_norm_cf32(a.data(), n);
    float simd_result = adapt::kernels::sum_norm_cf32(a.data(), n);

    REQUIRE(approx_eq(ref_result, simd_result));
  }
  std::printf("PASS\n");

  // Test fmac_f32
  std::printf("  fmac_f32: ");
  for (std::size_t n : sizes) {
    std::vector<float> a(n), out_ref(n), out_simd(n);
    for (std::size_t i = 0; i < n; ++i) {
      a[i] = gauss(rng);
      out_ref[i] = out_simd[i] = gauss(rng);
    }
    float scale = gauss(rng);

    ref::fmac_f32(out_ref.data(), scale, a.data(), n);
    adapt::kernels::fmac_f32(out_simd.data(), scale, a.data(), n);

    for (std::size_t i = 0; i < n; ++i) {
      REQUIRE(approx_eq(out_ref[i], out_simd[i]));
    }
  }
  std::printf("PASS\n");

  // Test complex multiply
  std::printf("  mul_cf32: ");
  for (std::size_t n : sizes) {
    std::vector<cf32> a(n), b(n), out_ref(n), out_simd(n);
    for (std::size_t i = 0; i < n; ++i) {
      a[i] = cf32{gauss(rng), gauss(rng)};
      b[i] = cf32{gauss(rng), gauss(rng)};
    }

    ref::mul_cf32(out_ref.data(), a.data(), b.data(), n);
    adapt::kernels::mul_cf32(out_simd.data(), a.data(), b.data(), n);

    for (std::size_t i = 0; i < n; ++i) {
      REQUIRE(approx_eq(out_ref[i], out_simd[i]));
    }
  }
  std::printf("PASS\n");

  // Test conjugate multiply
  std::printf("  conj_mul_cf32: ");
  for (std::size_t n : sizes) {
    std::vector<cf32> a(n), b(n), out_ref(n), out_simd(n);
    for (std::size_t i = 0; i < n; ++i) {
      a[i] = cf32{gauss(rng), gauss(rng)};
      b[i] = cf32{gauss(rng), gauss(rng)};
    }

    ref::conj_mul_cf32(out_ref.data(), a.data(), b.data(), n);
    adapt::kernels::conj_mul_cf32(out_simd.data(), a.data(), b.data(), n);

    for (std::size_t i = 0; i < n; ++i) {
      REQUIRE(approx_eq(out_ref[i], out_simd[i]));
    }
  }
  std::printf("PASS\n");

  std::printf("All SIMD kernel tests passed!\n");
  return 0;
}
