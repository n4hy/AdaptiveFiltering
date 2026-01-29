#pragma once

#include "kernel_config.hpp"

#if ADAPT_HAVE_AVX512

#include <immintrin.h>
#include <complex>
#include <cstddef>

namespace adapt {
namespace kernels {
namespace avx512 {

// ============================================================================
// AVX-512 optimized kernel implementations for x86_64
// Processes 16 floats or 8 complex floats per iteration
// Requires AVX-512F and AVX-512DQ extensions
// ============================================================================

// --- Real float operations ---

// Dot product using AVX-512
// Processes 16 floats per iteration with fused multiply-add
inline float dot_product_f32(const float* a, const float* b, std::size_t n) {
  __m512 acc = _mm512_setzero_ps();

  std::size_t i = 0;
  const std::size_t simd_end = n & ~15ULL;  // Round down to multiple of 16

  for (; i < simd_end; i += 16) {
    __m512 va = _mm512_loadu_ps(a + i);
    __m512 vb = _mm512_loadu_ps(b + i);
    acc = _mm512_fmadd_ps(va, vb, acc);
  }

  // Horizontal sum using AVX-512 reduce
  float result = _mm512_reduce_add_ps(acc);

  // Handle remaining elements
  for (; i < n; ++i) {
    result += a[i] * b[i];
  }

  return result;
}

// Fused multiply-add: out[i] += scale * a[i]
inline void fmac_f32(float* out, float scale, const float* a, std::size_t n) {
  __m512 vscale = _mm512_set1_ps(scale);

  std::size_t i = 0;
  const std::size_t simd_end = n & ~15ULL;

  for (; i < simd_end; i += 16) {
    __m512 vout = _mm512_loadu_ps(out + i);
    __m512 va = _mm512_loadu_ps(a + i);
    vout = _mm512_fmadd_ps(vscale, va, vout);
    _mm512_storeu_ps(out + i, vout);
  }

  for (; i < n; ++i) {
    out[i] += scale * a[i];
  }
}

// Sum of squares: sum(a[i]^2)
inline float sum_squares_f32(const float* a, std::size_t n) {
  __m512 acc = _mm512_setzero_ps();

  std::size_t i = 0;
  const std::size_t simd_end = n & ~15ULL;

  for (; i < simd_end; i += 16) {
    __m512 va = _mm512_loadu_ps(a + i);
    acc = _mm512_fmadd_ps(va, va, acc);
  }

  // Horizontal sum
  float result = _mm512_reduce_add_ps(acc);

  for (; i < n; ++i) {
    result += a[i] * a[i];
  }

  return result;
}

// --- Complex float operations ---
// AVX-512 processes 8 complex numbers (16 floats) per iteration

using cf32 = std::complex<float>;

// Complex dot product: sum(conj(a[i]) * b[i])
inline cf32 dot_product_cf32(const cf32* a, const cf32* b, std::size_t n) {
  const float* pa = reinterpret_cast<const float*>(a);
  const float* pb = reinterpret_cast<const float*>(b);

  __m512 acc_re = _mm512_setzero_ps();
  __m512 acc_im = _mm512_setzero_ps();

  // Sign mask for conjugate: negate imaginary parts of 'a'
  const __m512 conj_mask = _mm512_set_ps(
    -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f,
    -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);

  std::size_t i = 0;
  const std::size_t simd_end = n & ~7ULL;  // 8 complex per iteration

  for (; i < simd_end; i += 8) {
    __m512 va = _mm512_loadu_ps(pa + i * 2);
    __m512 vb = _mm512_loadu_ps(pb + i * 2);

    // Conjugate a
    __m512 va_conj = _mm512_mul_ps(va, conj_mask);

    // Complex multiply using addsub pattern
    __m512 ar = _mm512_moveldup_ps(va_conj);
    __m512 ai = _mm512_movehdup_ps(va_conj);

    __m512 t1 = _mm512_mul_ps(ar, vb);
    __m512 vb_swap = _mm512_permute_ps(vb, 0xB1);
    __m512 t2 = _mm512_mul_ps(ai, vb_swap);

    // addsub: [ar*br+ai*bi, ar*bi-ai*br, ...]
    __m512 prod = _mm512_fmaddsub_ps(ar, vb, t2);

    // Accumulate real (even indices) and imaginary (odd indices)
    // Use shuffle to separate and accumulate
    acc_re = _mm512_add_ps(acc_re, _mm512_maskz_compress_ps(0x5555, prod));
    acc_im = _mm512_add_ps(acc_im, _mm512_maskz_compress_ps(0xAAAA, prod));
  }

  // Horizontal sums
  float re = _mm512_reduce_add_ps(acc_re);
  float im = _mm512_reduce_add_ps(acc_im);

  // Handle remaining elements
  for (; i < n; ++i) {
    cf32 prod = std::conj(a[i]) * b[i];
    re += prod.real();
    im += prod.imag();
  }

  return cf32{re, im};
}

// Sum of squared magnitudes: sum(|a[i]|^2)
inline float sum_norm_cf32(const cf32* a, std::size_t n) {
  const float* pa = reinterpret_cast<const float*>(a);

  __m512 acc = _mm512_setzero_ps();

  std::size_t i = 0;
  const std::size_t simd_end = n & ~7ULL;

  for (; i < simd_end; i += 8) {
    __m512 va = _mm512_loadu_ps(pa + i * 2);
    acc = _mm512_fmadd_ps(va, va, acc);  // re^2 + im^2 for each
  }

  // Horizontal sum of all 16 elements
  float result = _mm512_reduce_add_ps(acc);

  for (; i < n; ++i) {
    result += std::norm(a[i]);
  }

  return result;
}

// Complex multiply: out[i] = a[i] * b[i]
inline void mul_cf32(cf32* out, const cf32* a, const cf32* b, std::size_t n) {
  float* pout = reinterpret_cast<float*>(out);
  const float* pa = reinterpret_cast<const float*>(a);
  const float* pb = reinterpret_cast<const float*>(b);

  std::size_t i = 0;
  const std::size_t simd_end = n & ~7ULL;

  for (; i < simd_end; i += 8) {
    __m512 va = _mm512_loadu_ps(pa + i * 2);
    __m512 vb = _mm512_loadu_ps(pb + i * 2);

    // Complex multiply
    __m512 ar = _mm512_moveldup_ps(va);
    __m512 ai = _mm512_movehdup_ps(va);

    __m512 t1 = _mm512_mul_ps(ar, vb);
    __m512 vb_swap = _mm512_permute_ps(vb, 0xB1);
    __m512 t2 = _mm512_mul_ps(ai, vb_swap);

    __m512 res = _mm512_fmaddsub_ps(ar, vb, t2);
    _mm512_storeu_ps(pout + i * 2, res);
  }

  for (; i < n; ++i) {
    out[i] = a[i] * b[i];
  }
}

// Conjugate multiply: out[i] = conj(a[i]) * b[i]
inline void conj_mul_cf32(cf32* out, const cf32* a, const cf32* b, std::size_t n) {
  float* pout = reinterpret_cast<float*>(out);
  const float* pa = reinterpret_cast<const float*>(a);
  const float* pb = reinterpret_cast<const float*>(b);

  // Sign mask for conjugate
  const __m512 conj_mask = _mm512_set_ps(
    -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f,
    -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);

  std::size_t i = 0;
  const std::size_t simd_end = n & ~7ULL;

  for (; i < simd_end; i += 8) {
    __m512 va = _mm512_loadu_ps(pa + i * 2);
    __m512 vb = _mm512_loadu_ps(pb + i * 2);

    // Conjugate a
    __m512 va_conj = _mm512_mul_ps(va, conj_mask);

    // Complex multiply
    __m512 ar = _mm512_moveldup_ps(va_conj);
    __m512 ai = _mm512_movehdup_ps(va_conj);

    __m512 t1 = _mm512_mul_ps(ar, vb);
    __m512 vb_swap = _mm512_permute_ps(vb, 0xB1);
    __m512 t2 = _mm512_mul_ps(ai, vb_swap);

    __m512 res = _mm512_fmaddsub_ps(ar, vb, t2);
    _mm512_storeu_ps(pout + i * 2, res);
  }

  for (; i < n; ++i) {
    out[i] = std::conj(a[i]) * b[i];
  }
}

// In-place scale: a[i] *= scale
inline void scale_inplace_cf32(cf32* a, float scale, std::size_t n) {
  float* pa = reinterpret_cast<float*>(a);
  __m512 vscale = _mm512_set1_ps(scale);

  std::size_t i = 0;
  const std::size_t simd_end = (n * 2) & ~15ULL;

  for (; i < simd_end; i += 16) {
    __m512 va = _mm512_loadu_ps(pa + i);
    va = _mm512_mul_ps(va, vscale);
    _mm512_storeu_ps(pa + i, va);
  }

  for (; i < n * 2; ++i) {
    pa[i] *= scale;
  }
}

// Complex fused multiply-add: out[i] += scale * a[i]
inline void fmac_cf32(cf32* out, cf32 scale, const cf32* a, std::size_t n) {
  float* pout = reinterpret_cast<float*>(out);
  const float* pa = reinterpret_cast<const float*>(a);

  std::size_t i = 0;
  const std::size_t simd_end = n & ~7ULL;

  for (; i < simd_end; i += 8) {
    __m512 va = _mm512_loadu_ps(pa + i * 2);
    __m512 vout = _mm512_loadu_ps(pout + i * 2);

    // Complex multiply scale * a using standard pattern
    __m512 sr = _mm512_set1_ps(scale.real());
    __m512 si = _mm512_set1_ps(scale.imag());

    __m512 t1 = _mm512_mul_ps(sr, va);
    __m512 va_swap = _mm512_permute_ps(va, 0xB1);
    __m512 t2 = _mm512_mul_ps(si, va_swap);

    __m512 res = _mm512_fmaddsub_ps(sr, va, t2);

    vout = _mm512_add_ps(vout, res);
    _mm512_storeu_ps(pout + i * 2, vout);
  }

  for (; i < n; ++i) {
    out[i] += scale * a[i];
  }
}

} // namespace avx512
} // namespace kernels
} // namespace adapt

#endif // ADAPT_HAVE_AVX512
