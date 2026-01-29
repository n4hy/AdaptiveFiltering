#pragma once

// Main kernel dispatcher header
// Automatically selects the best available SIMD implementation
// Priority: AVX-512 > AVX2 > NEON > Generic

#include "kernel_config.hpp"
#include "kernel_generic.hpp"

#if ADAPT_HAVE_AVX512
#include "kernel_avx512.hpp"
#endif

#if ADAPT_HAVE_AVX2
#include "kernel_avx2.hpp"
#endif

#if ADAPT_HAVE_NEON
#include "kernel_neon.hpp"
#endif

#include <complex>
#include <cstddef>

namespace adapt {
namespace kernels {

// ============================================================================
// Kernel Dispatcher
// Provides a unified interface that routes to the best available implementation
// ============================================================================

using cf32 = std::complex<float>;

// --- Real float kernels ---

inline float dot_product_f32(const float* a, const float* b, std::size_t n) {
#if ADAPT_HAVE_AVX512
  if (cpu_features().avx512) {
    return avx512::dot_product_f32(a, b, n);
  }
#endif
#if ADAPT_HAVE_AVX2
  if (cpu_features().avx2 && cpu_features().fma) {
    return avx2::dot_product_f32(a, b, n);
  }
#endif
#if ADAPT_HAVE_NEON
  return neon::dot_product_f32(a, b, n);
#endif
  return generic::dot_product_f32(a, b, n);
}

inline void fmac_f32(float* out, float scale, const float* a, std::size_t n) {
#if ADAPT_HAVE_AVX512
  if (cpu_features().avx512) {
    avx512::fmac_f32(out, scale, a, n);
    return;
  }
#endif
#if ADAPT_HAVE_AVX2
  if (cpu_features().avx2 && cpu_features().fma) {
    avx2::fmac_f32(out, scale, a, n);
    return;
  }
#endif
#if ADAPT_HAVE_NEON
  neon::fmac_f32(out, scale, a, n);
  return;
#endif
  generic::fmac_f32(out, scale, a, n);
}

inline float sum_squares_f32(const float* a, std::size_t n) {
#if ADAPT_HAVE_AVX512
  if (cpu_features().avx512) {
    return avx512::sum_squares_f32(a, n);
  }
#endif
#if ADAPT_HAVE_AVX2
  if (cpu_features().avx2 && cpu_features().fma) {
    return avx2::sum_squares_f32(a, n);
  }
#endif
#if ADAPT_HAVE_NEON
  return neon::sum_squares_f32(a, n);
#endif
  return generic::sum_squares_f32(a, n);
}

// --- Complex float kernels ---

inline cf32 dot_product_cf32(const cf32* a, const cf32* b, std::size_t n) {
#if ADAPT_HAVE_AVX512
  if (cpu_features().avx512) {
    return avx512::dot_product_cf32(a, b, n);
  }
#endif
#if ADAPT_HAVE_AVX2
  if (cpu_features().avx2 && cpu_features().fma) {
    return avx2::dot_product_cf32(a, b, n);
  }
#endif
#if ADAPT_HAVE_NEON
  return neon::dot_product_cf32(a, b, n);
#endif
  return generic::dot_product_cf32(a, b, n);
}

inline void fmac_cf32(cf32* out, cf32 scale, const cf32* a, std::size_t n) {
#if ADAPT_HAVE_AVX512
  if (cpu_features().avx512) {
    avx512::fmac_cf32(out, scale, a, n);
    return;
  }
#endif
#if ADAPT_HAVE_AVX2
  if (cpu_features().avx2 && cpu_features().fma) {
    avx2::fmac_cf32(out, scale, a, n);
    return;
  }
#endif
#if ADAPT_HAVE_NEON
  neon::fmac_cf32(out, scale, a, n);
  return;
#endif
  generic::fmac_cf32(out, scale, a, n);
}

inline float sum_norm_cf32(const cf32* a, std::size_t n) {
#if ADAPT_HAVE_AVX512
  if (cpu_features().avx512) {
    return avx512::sum_norm_cf32(a, n);
  }
#endif
#if ADAPT_HAVE_AVX2
  if (cpu_features().avx2 && cpu_features().fma) {
    return avx2::sum_norm_cf32(a, n);
  }
#endif
#if ADAPT_HAVE_NEON
  return neon::sum_norm_cf32(a, n);
#endif
  return generic::sum_norm_cf32(a, n);
}

inline void mul_cf32(cf32* out, const cf32* a, const cf32* b, std::size_t n) {
#if ADAPT_HAVE_AVX512
  if (cpu_features().avx512) {
    avx512::mul_cf32(out, a, b, n);
    return;
  }
#endif
#if ADAPT_HAVE_AVX2
  if (cpu_features().avx2 && cpu_features().fma) {
    avx2::mul_cf32(out, a, b, n);
    return;
  }
#endif
#if ADAPT_HAVE_NEON
  neon::mul_cf32(out, a, b, n);
  return;
#endif
  generic::mul_cf32(out, a, b, n);
}

inline void conj_mul_cf32(cf32* out, const cf32* a, const cf32* b, std::size_t n) {
#if ADAPT_HAVE_AVX512
  if (cpu_features().avx512) {
    avx512::conj_mul_cf32(out, a, b, n);
    return;
  }
#endif
#if ADAPT_HAVE_AVX2
  if (cpu_features().avx2 && cpu_features().fma) {
    avx2::conj_mul_cf32(out, a, b, n);
    return;
  }
#endif
#if ADAPT_HAVE_NEON
  neon::conj_mul_cf32(out, a, b, n);
  return;
#endif
  generic::conj_mul_cf32(out, a, b, n);
}

inline void scale_inplace_cf32(cf32* a, float scale, std::size_t n) {
#if ADAPT_HAVE_AVX512
  if (cpu_features().avx512) {
    avx512::scale_inplace_cf32(a, scale, n);
    return;
  }
#endif
#if ADAPT_HAVE_AVX2
  if (cpu_features().avx2) {
    avx2::scale_inplace_cf32(a, scale, n);
    return;
  }
#endif
#if ADAPT_HAVE_NEON
  neon::scale_inplace_cf32(a, scale, n);
  return;
#endif
  generic::scale_inplace_cf32(a, scale, n);
}

// ============================================================================
// Type-generic kernel wrappers for use in templates
// ============================================================================

template <typename T>
inline T dot_product(const T* a, const T* b, std::size_t n);

template <>
inline float dot_product<float>(const float* a, const float* b, std::size_t n) {
  return dot_product_f32(a, b, n);
}

template <>
inline cf32 dot_product<cf32>(const cf32* a, const cf32* b, std::size_t n) {
  return dot_product_cf32(a, b, n);
}

template <typename T>
inline void fmac(T* out, T scale, const T* a, std::size_t n);

template <>
inline void fmac<float>(float* out, float scale, const float* a, std::size_t n) {
  fmac_f32(out, scale, a, n);
}

template <>
inline void fmac<cf32>(cf32* out, cf32 scale, const cf32* a, std::size_t n) {
  fmac_cf32(out, scale, a, n);
}

template <typename T>
inline float sum_norm(const T* a, std::size_t n);

template <>
inline float sum_norm<float>(const float* a, std::size_t n) {
  return sum_squares_f32(a, n);
}

template <>
inline float sum_norm<cf32>(const cf32* a, std::size_t n) {
  return sum_norm_cf32(a, n);
}

} // namespace kernels
} // namespace adapt
