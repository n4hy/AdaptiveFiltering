#pragma once

#include "kernel_config.hpp"

#if ADAPT_HAVE_AVX2

#include <immintrin.h>
#include <complex>
#include <cstddef>

namespace adapt {
namespace kernels {
namespace avx2 {

// ============================================================================
// AVX2 + FMA optimized kernel implementations for x86_64
// Processes 8 floats or 4 complex floats per iteration
// ============================================================================

// --- Real float operations ---

// Dot product using AVX2 + FMA
// Processes 8 floats per iteration with fused multiply-add
inline float dot_product_f32(const float* a, const float* b, std::size_t n) {
  __m256 acc = _mm256_setzero_ps();

  std::size_t i = 0;
  const std::size_t simd_end = n & ~7ULL;  // Round down to multiple of 8

  for (; i < simd_end; i += 8) {
    __m256 va = _mm256_loadu_ps(a + i);
    __m256 vb = _mm256_loadu_ps(b + i);
    acc = _mm256_fmadd_ps(va, vb, acc);
  }

  // Horizontal sum of acc
  __m128 hi = _mm256_extractf128_ps(acc, 1);
  __m128 lo = _mm256_castps256_ps128(acc);
  __m128 sum4 = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(sum4);
  __m128 sum2 = _mm_add_ps(sum4, shuf);
  shuf = _mm_movehl_ps(shuf, sum2);
  __m128 sum1 = _mm_add_ss(sum2, shuf);
  float result = _mm_cvtss_f32(sum1);

  // Handle remaining elements
  for (; i < n; ++i) {
    result += a[i] * b[i];
  }

  return result;
}

// Fused multiply-add: out[i] += scale * a[i]
inline void fmac_f32(float* out, float scale, const float* a, std::size_t n) {
  __m256 vscale = _mm256_set1_ps(scale);

  std::size_t i = 0;
  const std::size_t simd_end = n & ~7ULL;

  for (; i < simd_end; i += 8) {
    __m256 vout = _mm256_loadu_ps(out + i);
    __m256 va = _mm256_loadu_ps(a + i);
    vout = _mm256_fmadd_ps(vscale, va, vout);
    _mm256_storeu_ps(out + i, vout);
  }

  for (; i < n; ++i) {
    out[i] += scale * a[i];
  }
}

// Sum of squares: sum(a[i]^2)
inline float sum_squares_f32(const float* a, std::size_t n) {
  __m256 acc = _mm256_setzero_ps();

  std::size_t i = 0;
  const std::size_t simd_end = n & ~7ULL;

  for (; i < simd_end; i += 8) {
    __m256 va = _mm256_loadu_ps(a + i);
    acc = _mm256_fmadd_ps(va, va, acc);
  }

  // Horizontal sum
  __m128 hi = _mm256_extractf128_ps(acc, 1);
  __m128 lo = _mm256_castps256_ps128(acc);
  __m128 sum4 = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(sum4);
  __m128 sum2 = _mm_add_ps(sum4, shuf);
  shuf = _mm_movehl_ps(shuf, sum2);
  __m128 sum1 = _mm_add_ss(sum2, shuf);
  float result = _mm_cvtss_f32(sum1);

  for (; i < n; ++i) {
    result += a[i] * a[i];
  }

  return result;
}

// --- Complex float operations ---
// Complex floats are stored as interleaved [re, im, re, im, ...]
// AVX2 processes 4 complex numbers (8 floats) per iteration

using cf32 = std::complex<float>;

// Complex dot product: sum(conj(a[i]) * b[i])
// AVX2 optimized version processing 4 complex numbers per iteration
inline cf32 dot_product_cf32(const cf32* a, const cf32* b, std::size_t n) {
  const float* pa = reinterpret_cast<const float*>(a);
  const float* pb = reinterpret_cast<const float*>(b);

  // Single interleaved accumulator [re, im, re, im, ...]
  __m256 acc = _mm256_setzero_ps();

  // Sign mask for conjugate: negate imaginary parts of 'a'
  // Pattern: [1, -1, 1, -1, 1, -1, 1, -1] for [re, im, re, im, ...]
  const __m256 conj_mask = _mm256_set_ps(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);

  std::size_t i = 0;
  const std::size_t simd_end = n & ~3ULL;  // 4 complex per iteration

  for (; i < simd_end; i += 4) {
    __m256 va = _mm256_loadu_ps(pa + i * 2);
    __m256 vb = _mm256_loadu_ps(pb + i * 2);

    // Conjugate a: negate imaginary parts
    __m256 va_conj = _mm256_mul_ps(va, conj_mask);

    // Complex multiply: conj(a) * b
    // Result: (ar*br + ai*bi) + j*(ar*bi - ai*br)
    __m256 ar = _mm256_moveldup_ps(va_conj);  // [ar, ar, ar, ar, ...]
    __m256 ai = _mm256_movehdup_ps(va_conj);  // [-ai, -ai, -ai, -ai, ...]

    __m256 vb_swap = _mm256_shuffle_ps(vb, vb, 0xB1);  // [bi, br, bi, br, ...]
    __m256 t2 = _mm256_mul_ps(ai, vb_swap);            // [-ai*bi, -ai*br, ...]

    // addsub: even positions add, odd positions subtract
    // prod[even] = ar*br - (-ai*bi) = ar*br + ai*bi (real)
    // prod[odd]  = ar*bi + (-ai*br) = ar*bi - ai*br (imag)
    __m256 prod = _mm256_addsub_ps(_mm256_mul_ps(ar, vb), t2);

    acc = _mm256_add_ps(acc, prod);
  }

  // Extract real (even indices) and imaginary (odd indices) parts
  // acc = [re0, im0, re1, im1 | re2, im2, re3, im3]
  __m128 lo = _mm256_castps256_ps128(acc);   // [re0, im0, re1, im1]
  __m128 hi = _mm256_extractf128_ps(acc, 1); // [re2, im2, re3, im3]

  // Deinterleave using shuffle: 0x88 selects elements 0,2; 0xDD selects elements 1,3
  __m128 reals = _mm_shuffle_ps(lo, hi, 0x88);  // [re0, re1, re2, re3]
  __m128 imags = _mm_shuffle_ps(lo, hi, 0xDD);  // [im0, im1, im2, im3]

  // Horizontal sum for reals
  __m128 sum_re = _mm_add_ps(reals, _mm_movehl_ps(reals, reals));
  sum_re = _mm_add_ss(sum_re, _mm_shuffle_ps(sum_re, sum_re, 1));
  float re = _mm_cvtss_f32(sum_re);

  // Horizontal sum for imags
  __m128 sum_im = _mm_add_ps(imags, _mm_movehl_ps(imags, imags));
  sum_im = _mm_add_ss(sum_im, _mm_shuffle_ps(sum_im, sum_im, 1));
  float im = _mm_cvtss_f32(sum_im);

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

  __m256 acc = _mm256_setzero_ps();

  std::size_t i = 0;
  const std::size_t simd_end = n & ~3ULL;

  for (; i < simd_end; i += 4) {
    __m256 va = _mm256_loadu_ps(pa + i * 2);
    acc = _mm256_fmadd_ps(va, va, acc);  // re^2 + im^2 for each
  }

  // Horizontal sum of all 8 elements (pairs of re^2+im^2)
  __m128 hi = _mm256_extractf128_ps(acc, 1);
  __m128 lo = _mm256_castps256_ps128(acc);
  __m128 sum4 = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(sum4);
  __m128 sum2 = _mm_add_ps(sum4, shuf);
  shuf = _mm_movehl_ps(shuf, sum2);
  __m128 sum1 = _mm_add_ss(sum2, shuf);
  float result = _mm_cvtss_f32(sum1);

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
  const std::size_t simd_end = n & ~3ULL;

  for (; i < simd_end; i += 4) {
    __m256 va = _mm256_loadu_ps(pa + i * 2);
    __m256 vb = _mm256_loadu_ps(pb + i * 2);

    // Complex multiply: (ar+j*ai)*(br+j*bi) = (ar*br-ai*bi) + j*(ar*bi+ai*br)
    __m256 ar = _mm256_moveldup_ps(va);
    __m256 ai = _mm256_movehdup_ps(va);

    __m256 t1 = _mm256_mul_ps(ar, vb);
    __m256 vb_swap = _mm256_shuffle_ps(vb, vb, 0xB1);
    __m256 t2 = _mm256_mul_ps(ai, vb_swap);

    __m256 res = _mm256_addsub_ps(t1, t2);
    _mm256_storeu_ps(pout + i * 2, res);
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

  // Sign mask to negate imaginary parts for conjugate
  const __m256 conj_mask = _mm256_set_ps(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);

  std::size_t i = 0;
  const std::size_t simd_end = n & ~3ULL;

  for (; i < simd_end; i += 4) {
    __m256 va = _mm256_loadu_ps(pa + i * 2);
    __m256 vb = _mm256_loadu_ps(pb + i * 2);

    // Conjugate a
    __m256 va_conj = _mm256_mul_ps(va, conj_mask);

    // Complex multiply
    __m256 ar = _mm256_moveldup_ps(va_conj);
    __m256 ai = _mm256_movehdup_ps(va_conj);

    __m256 t1 = _mm256_mul_ps(ar, vb);
    __m256 vb_swap = _mm256_shuffle_ps(vb, vb, 0xB1);
    __m256 t2 = _mm256_mul_ps(ai, vb_swap);

    __m256 res = _mm256_addsub_ps(t1, t2);
    _mm256_storeu_ps(pout + i * 2, res);
  }

  for (; i < n; ++i) {
    out[i] = std::conj(a[i]) * b[i];
  }
}

// In-place scale: a[i] *= scale
inline void scale_inplace_cf32(cf32* a, float scale, std::size_t n) {
  float* pa = reinterpret_cast<float*>(a);
  __m256 vscale = _mm256_set1_ps(scale);

  std::size_t i = 0;
  const std::size_t simd_end = (n * 2) & ~7ULL;

  for (; i < simd_end; i += 8) {
    __m256 va = _mm256_loadu_ps(pa + i);
    va = _mm256_mul_ps(va, vscale);
    _mm256_storeu_ps(pa + i, va);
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
  const std::size_t simd_end = n & ~3ULL;

  for (; i < simd_end; i += 4) {
    __m256 va = _mm256_loadu_ps(pa + i * 2);
    __m256 vout = _mm256_loadu_ps(pout + i * 2);

    // Complex multiply: scale * a
    // va = [ar0, ai0, ar1, ai1, ar2, ai2, ar3, ai3]

    // Broadcast scale components
    __m256 sr = _mm256_set1_ps(scale.real());
    __m256 si = _mm256_set1_ps(scale.imag());

    // (sr + j*si) * (ar + j*ai) = (sr*ar - si*ai) + j*(sr*ai + si*ar)
    // Using addsub pattern: t1 = sr*va, t2 = si*va_swap
    // Result: addsub(t1, t2) = [sr*ar - si*ai, sr*ai + si*ar, ...]

    __m256 t1 = _mm256_mul_ps(sr, va);  // [sr*ar, sr*ai, sr*ar, sr*ai, ...]

    // Swap real/imag in va for second term
    __m256 va_swap = _mm256_shuffle_ps(va, va, 0xB1);  // [ai0, ar0, ai1, ar1, ...]
    __m256 t2 = _mm256_mul_ps(si, va_swap);  // [si*ai, si*ar, si*ai, si*ar, ...]

    // addsub: even positions subtract, odd positions add
    // Result: [sr*ar - si*ai, sr*ai + si*ar, ...] = [re, im, re, im, ...]
    __m256 res = _mm256_addsub_ps(t1, t2);

    vout = _mm256_add_ps(vout, res);
    _mm256_storeu_ps(pout + i * 2, vout);
  }

  for (; i < n; ++i) {
    out[i] += scale * a[i];
  }
}

} // namespace avx2
} // namespace kernels
} // namespace adapt

#endif // ADAPT_HAVE_AVX2
