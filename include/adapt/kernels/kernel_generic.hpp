#pragma once

#include <complex>
#include <cstddef>

namespace adapt {
namespace kernels {
namespace generic {

// ============================================================================
// Generic (portable) kernel implementations
// These serve as fallbacks when SIMD is not available
// ============================================================================

// --- Real float operations ---

// Dot product: sum(a[i] * b[i])
inline float dot_product_f32(const float* a, const float* b, std::size_t n) {
  float acc = 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    acc += a[i] * b[i];
  }
  return acc;
}

// Fused multiply-add: out[i] += scale * a[i]
inline void fmac_f32(float* out, float scale, const float* a, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    out[i] += scale * a[i];
  }
}

// Sum of squares: sum(a[i]^2)
inline float sum_squares_f32(const float* a, std::size_t n) {
  float acc = 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    acc += a[i] * a[i];
  }
  return acc;
}

// --- Complex float operations ---

using cf32 = std::complex<float>;

// Complex dot product: sum(conj(a[i]) * b[i])
// This is the standard Hermitian inner product <a, b> = a^H * b
inline cf32 dot_product_cf32(const cf32* a, const cf32* b, std::size_t n) {
  cf32 acc{0.0f, 0.0f};
  for (std::size_t i = 0; i < n; ++i) {
    acc += std::conj(a[i]) * b[i];
  }
  return acc;
}

// Complex fused multiply-add: out[i] += scale * a[i]
// where scale is a complex scalar
inline void fmac_cf32(cf32* out, cf32 scale, const cf32* a, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    out[i] += scale * a[i];
  }
}

// Sum of squared magnitudes: sum(|a[i]|^2) = sum(norm(a[i]))
inline float sum_norm_cf32(const cf32* a, std::size_t n) {
  float acc = 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    acc += std::norm(a[i]);
  }
  return acc;
}

// Complex-by-complex element-wise multiply: out[i] = a[i] * b[i]
inline void mul_cf32(cf32* out, const cf32* a, const cf32* b, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = a[i] * b[i];
  }
}

// Conjugate multiply: out[i] = conj(a[i]) * b[i]
inline void conj_mul_cf32(cf32* out, const cf32* a, const cf32* b, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = std::conj(a[i]) * b[i];
  }
}

// Scale vector: out[i] = scale * a[i]
inline void scale_cf32(cf32* out, float scale, const cf32* a, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = scale * a[i];
  }
}

// In-place scale: a[i] *= scale
inline void scale_inplace_cf32(cf32* a, float scale, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    a[i] *= scale;
  }
}

} // namespace generic
} // namespace kernels
} // namespace adapt
