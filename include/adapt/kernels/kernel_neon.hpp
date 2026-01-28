#pragma once

#include "kernel_config.hpp"

#if ADAPT_HAVE_NEON

#include <arm_neon.h>
#include <complex>
#include <cstddef>

namespace adapt {
namespace kernels {
namespace neon {

// ============================================================================
// ARM NEON optimized kernel implementations
// Optimized for Raspberry Pi 4/5 (Cortex-A72/A76) and other AArch64 devices
// Processes 4 floats or 2 complex floats per iteration
// ============================================================================

// --- Real float operations ---

// Dot product using NEON
// Processes 4 floats per iteration with fused multiply-add
inline float dot_product_f32(const float* a, const float* b, std::size_t n) {
  float32x4_t acc = vdupq_n_f32(0.0f);

  std::size_t i = 0;
  const std::size_t simd_end = n & ~3ULL;  // Round down to multiple of 4

  for (; i < simd_end; i += 4) {
    float32x4_t va = vld1q_f32(a + i);
    float32x4_t vb = vld1q_f32(b + i);
    acc = vfmaq_f32(acc, va, vb);  // FMA: acc += va * vb
  }

  // Horizontal sum of acc (pairwise add)
  float32x2_t sum2 = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
  float32x2_t sum1 = vpadd_f32(sum2, sum2);
  float result = vget_lane_f32(sum1, 0);

  // Handle remaining elements
  for (; i < n; ++i) {
    result += a[i] * b[i];
  }

  return result;
}

// Fused multiply-add: out[i] += scale * a[i]
inline void fmac_f32(float* out, float scale, const float* a, std::size_t n) {
  float32x4_t vscale = vdupq_n_f32(scale);

  std::size_t i = 0;
  const std::size_t simd_end = n & ~3ULL;

  for (; i < simd_end; i += 4) {
    float32x4_t vout = vld1q_f32(out + i);
    float32x4_t va = vld1q_f32(a + i);
    vout = vfmaq_f32(vout, vscale, va);
    vst1q_f32(out + i, vout);
  }

  for (; i < n; ++i) {
    out[i] += scale * a[i];
  }
}

// Sum of squares: sum(a[i]^2)
inline float sum_squares_f32(const float* a, std::size_t n) {
  float32x4_t acc = vdupq_n_f32(0.0f);

  std::size_t i = 0;
  const std::size_t simd_end = n & ~3ULL;

  for (; i < simd_end; i += 4) {
    float32x4_t va = vld1q_f32(a + i);
    acc = vfmaq_f32(acc, va, va);
  }

  // Horizontal sum
  float32x2_t sum2 = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
  float32x2_t sum1 = vpadd_f32(sum2, sum2);
  float result = vget_lane_f32(sum1, 0);

  for (; i < n; ++i) {
    result += a[i] * a[i];
  }

  return result;
}

// --- Complex float operations ---
// NEON processes 2 complex numbers (4 floats) per iteration

using cf32 = std::complex<float>;

// Complex dot product: sum(conj(a[i]) * b[i])
inline cf32 dot_product_cf32(const cf32* a, const cf32* b, std::size_t n) {
  float32x4_t acc_re = vdupq_n_f32(0.0f);
  float32x4_t acc_im = vdupq_n_f32(0.0f);

  const float* pa = reinterpret_cast<const float*>(a);
  const float* pb = reinterpret_cast<const float*>(b);

  std::size_t i = 0;
  const std::size_t simd_end = n & ~1ULL;  // 2 complex per iteration

  for (; i < simd_end; i += 2) {
    // Load 2 complex numbers: [ar0, ai0, ar1, ai1]
    float32x4_t va = vld1q_f32(pa + i * 2);
    float32x4_t vb = vld1q_f32(pb + i * 2);

    // Deinterleave to get [ar0, ar1] and [ai0, ai1]
    float32x2x2_t va_split = vuzp_f32(vget_low_f32(va), vget_high_f32(va));
    float32x2x2_t vb_split = vuzp_f32(vget_low_f32(vb), vget_high_f32(vb));

    float32x2_t ar = va_split.val[0];  // [ar0, ar1]
    float32x2_t ai = va_split.val[1];  // [ai0, ai1]
    float32x2_t br = vb_split.val[0];  // [br0, br1]
    float32x2_t bi = vb_split.val[1];  // [bi0, bi1]

    // conj(a)*b = (ar*br + ai*bi) + j*(ar*bi - ai*br)
    float32x2_t re = vmla_f32(vmul_f32(ar, br), ai, bi);  // ar*br + ai*bi
    float32x2_t im = vmls_f32(vmul_f32(ar, bi), ai, br);  // ar*bi - ai*br

    // Accumulate into 4-wide vectors (using low half)
    acc_re = vcombine_f32(vadd_f32(vget_low_f32(acc_re), re), vget_high_f32(acc_re));
    acc_im = vcombine_f32(vadd_f32(vget_low_f32(acc_im), im), vget_high_f32(acc_im));
  }

  // Horizontal sum
  float32x2_t sum_re = vpadd_f32(vget_low_f32(acc_re), vget_low_f32(acc_re));
  float32x2_t sum_im = vpadd_f32(vget_low_f32(acc_im), vget_low_f32(acc_im));
  float re = vget_lane_f32(sum_re, 0);
  float im = vget_lane_f32(sum_im, 0);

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
  float32x4_t acc = vdupq_n_f32(0.0f);

  std::size_t i = 0;
  const std::size_t simd_end = n & ~1ULL;

  for (; i < simd_end; i += 2) {
    float32x4_t va = vld1q_f32(pa + i * 2);
    acc = vfmaq_f32(acc, va, va);  // re^2 + im^2
  }

  // Horizontal sum of all 4 elements
  float32x2_t sum2 = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
  float32x2_t sum1 = vpadd_f32(sum2, sum2);
  float result = vget_lane_f32(sum1, 0);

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
  const std::size_t simd_end = n & ~1ULL;

  for (; i < simd_end; i += 2) {
    float32x4_t va = vld1q_f32(pa + i * 2);
    float32x4_t vb = vld1q_f32(pb + i * 2);

    // Deinterleave
    float32x2x2_t va_split = vuzp_f32(vget_low_f32(va), vget_high_f32(va));
    float32x2x2_t vb_split = vuzp_f32(vget_low_f32(vb), vget_high_f32(vb));

    float32x2_t ar = va_split.val[0];
    float32x2_t ai = va_split.val[1];
    float32x2_t br = vb_split.val[0];
    float32x2_t bi = vb_split.val[1];

    // (ar+j*ai)*(br+j*bi) = (ar*br - ai*bi) + j*(ar*bi + ai*br)
    float32x2_t re = vmls_f32(vmul_f32(ar, br), ai, bi);  // ar*br - ai*bi
    float32x2_t im = vmla_f32(vmul_f32(ar, bi), ai, br);  // ar*bi + ai*br

    // Interleave back
    float32x2x2_t result;
    result.val[0] = re;
    result.val[1] = im;
    float32x4_t vout = vcombine_f32(vzip_f32(re, im).val[0], vzip_f32(re, im).val[1]);
    vst1q_f32(pout + i * 2, vout);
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

  std::size_t i = 0;
  const std::size_t simd_end = n & ~1ULL;

  for (; i < simd_end; i += 2) {
    float32x4_t va = vld1q_f32(pa + i * 2);
    float32x4_t vb = vld1q_f32(pb + i * 2);

    // Deinterleave
    float32x2x2_t va_split = vuzp_f32(vget_low_f32(va), vget_high_f32(va));
    float32x2x2_t vb_split = vuzp_f32(vget_low_f32(vb), vget_high_f32(vb));

    float32x2_t ar = va_split.val[0];
    float32x2_t ai = va_split.val[1];
    float32x2_t br = vb_split.val[0];
    float32x2_t bi = vb_split.val[1];

    // conj(a)*b = (ar*br + ai*bi) + j*(ar*bi - ai*br)
    float32x2_t re = vmla_f32(vmul_f32(ar, br), ai, bi);  // ar*br + ai*bi
    float32x2_t im = vmls_f32(vmul_f32(ar, bi), ai, br);  // ar*bi - ai*br

    // Interleave back
    float32x4_t vout = vcombine_f32(vzip_f32(re, im).val[0], vzip_f32(re, im).val[1]);
    vst1q_f32(pout + i * 2, vout);
  }

  for (; i < n; ++i) {
    out[i] = std::conj(a[i]) * b[i];
  }
}

// In-place scale: a[i] *= scale
inline void scale_inplace_cf32(cf32* a, float scale, std::size_t n) {
  float* pa = reinterpret_cast<float*>(a);
  float32x4_t vscale = vdupq_n_f32(scale);

  std::size_t i = 0;
  const std::size_t simd_end = (n * 2) & ~3ULL;

  for (; i < simd_end; i += 4) {
    float32x4_t va = vld1q_f32(pa + i);
    va = vmulq_f32(va, vscale);
    vst1q_f32(pa + i, va);
  }

  for (; i < n * 2; ++i) {
    pa[i] *= scale;
  }
}

// Complex fused multiply-add: out[i] += scale * a[i]
inline void fmac_cf32(cf32* out, cf32 scale, const cf32* a, std::size_t n) {
  float* pout = reinterpret_cast<float*>(out);
  const float* pa = reinterpret_cast<const float*>(a);

  float32x2_t scale_re = vdup_n_f32(scale.real());
  float32x2_t scale_im = vdup_n_f32(scale.imag());

  std::size_t i = 0;
  const std::size_t simd_end = n & ~1ULL;

  for (; i < simd_end; i += 2) {
    float32x4_t va = vld1q_f32(pa + i * 2);
    float32x4_t vout = vld1q_f32(pout + i * 2);

    // Deinterleave
    float32x2x2_t va_split = vuzp_f32(vget_low_f32(va), vget_high_f32(va));
    float32x2_t ar = va_split.val[0];
    float32x2_t ai = va_split.val[1];

    // Complex multiply: scale * a
    // (sr + j*si) * (ar + j*ai) = (sr*ar - si*ai) + j*(sr*ai + si*ar)
    float32x2_t res_re = vmls_f32(vmul_f32(scale_re, ar), scale_im, ai);
    float32x2_t res_im = vmla_f32(vmul_f32(scale_re, ai), scale_im, ar);

    // Interleave and add to output
    float32x4_t vres = vcombine_f32(vzip_f32(res_re, res_im).val[0], vzip_f32(res_re, res_im).val[1]);
    vout = vaddq_f32(vout, vres);
    vst1q_f32(pout + i * 2, vout);
  }

  for (; i < n; ++i) {
    out[i] += scale * a[i];
  }
}

} // namespace neon
} // namespace kernels
} // namespace adapt

#endif // ADAPT_HAVE_NEON
