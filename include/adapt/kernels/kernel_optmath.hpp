#pragma once

// OptMathKernels Integration Bridge
// Maps AdaptiveFiltering kernel API to OptMathKernels library
// Enable with -DADAPT_USE_OPTMATH=ON in CMake

#ifdef ADAPT_USE_OPTMATH

#include <optmath/neon_kernels.hpp>
#include <optmath/cuda_backend.hpp>
#include <complex>
#include <cstddef>
#include <cstring>

namespace adapt {
namespace kernels {
namespace optmath_bridge {

using cf32 = std::complex<float>;

// ============================================================================
// NEON Kernel Bridges (for ARM platforms like Raspberry Pi 5)
// These map AdaptiveFiltering's kernel API to OptMathKernels' NEON functions
// ============================================================================

#if defined(__ARM_NEON) || defined(__aarch64__)

// --- Real float operations ---

inline float dot_product_f32(const float* a, const float* b, std::size_t n) {
  return optmath::neon::neon_dot_f32(a, b, n);
}

inline void fmac_f32(float* out, float scale, const float* a, std::size_t n) {
  // Use OptMath NEON mul + add: out += scale * a
  // Allocate thread-local temp to hold scale * a
  thread_local std::vector<float> tmp;
  tmp.resize(n);
  // Broadcast scale and multiply
  thread_local std::vector<float> scale_vec;
  scale_vec.assign(n, scale);
  optmath::neon::neon_mul_f32(tmp.data(), scale_vec.data(), a, n);
  optmath::neon::neon_add_f32(out, out, tmp.data(), n);
}

inline float sum_squares_f32(const float* a, std::size_t n) {
  // OptMath has neon_norm_f32 which computes sqrt(sum(a[i]^2))
  // We need sum(a[i]^2), so square the result
  float norm = optmath::neon::neon_norm_f32(a, n);
  return norm * norm;
}

// --- Complex float operations ---

// Helper to convert from AoS (interleaved) to SoA for OptMath complex functions
inline void aos_to_soa(const cf32* aos, float* re, float* im, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    re[i] = aos[i].real();
    im[i] = aos[i].imag();
  }
}

inline void soa_to_aos(const float* re, const float* im, cf32* aos, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    aos[i] = cf32{re[i], im[i]};
  }
}

inline cf32 dot_product_cf32(const cf32* a, const cf32* b, std::size_t n) {
  // OptMath uses SoA format, need to convert
  // For small n, the conversion overhead may not be worth it
  if (n < 64) {
    // Fall back to scalar for small arrays
    cf32 acc{0.0f, 0.0f};
    for (std::size_t i = 0; i < n; ++i) {
      acc += std::conj(a[i]) * b[i];
    }
    return acc;
  }

  // Allocate temp buffers (consider using thread_local for performance)
  thread_local std::vector<float> a_re, a_im, b_re, b_im;
  a_re.resize(n); a_im.resize(n);
  b_re.resize(n); b_im.resize(n);

  aos_to_soa(a, a_re.data(), a_im.data(), n);
  aos_to_soa(b, b_re.data(), b_im.data(), n);

  float out_re, out_im;
  optmath::neon::neon_complex_dot_f32(&out_re, &out_im,
                                       a_re.data(), a_im.data(),
                                       b_re.data(), b_im.data(), n);

  return cf32{out_re, out_im};
}

inline float sum_norm_cf32(const cf32* a, std::size_t n) {
  // sum(|a[i]|^2) = sum(re^2 + im^2)
  // OptMath has neon_complex_magnitude_squared_f32 for SoA format

  if (n < 64) {
    // Scalar for small arrays
    float acc = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
      acc += std::norm(a[i]);
    }
    return acc;
  }

  thread_local std::vector<float> re, im, mag_sq;
  re.resize(n); im.resize(n); mag_sq.resize(n);

  aos_to_soa(a, re.data(), im.data(), n);
  optmath::neon::neon_complex_magnitude_squared_f32(mag_sq.data(), re.data(), im.data(), n);

  return optmath::neon::neon_reduce_sum_f32(mag_sq.data(), n);
}

inline void mul_cf32(cf32* out, const cf32* a, const cf32* b, std::size_t n) {
  // Complex multiply using interleaved format
  optmath::neon::neon_complex_mul_interleaved_f32(
    reinterpret_cast<float*>(out),
    reinterpret_cast<const float*>(a),
    reinterpret_cast<const float*>(b),
    n);
}

inline void conj_mul_cf32(cf32* out, const cf32* a, const cf32* b, std::size_t n) {
  // Conjugate multiply using interleaved format
  optmath::neon::neon_complex_conj_mul_interleaved_f32(
    reinterpret_cast<float*>(out),
    reinterpret_cast<const float*>(a),
    reinterpret_cast<const float*>(b),
    n);
}

inline void scale_inplace_cf32(cf32* a, float scale, std::size_t n) {
  // Scale complex array in place using OptMath NEON
  // Treat as 2*n floats (interleaved re/im)
  float* pa = reinterpret_cast<float*>(a);
  const std::size_t total = n * 2;
  thread_local std::vector<float> scale_vec;
  scale_vec.assign(total, scale);
  optmath::neon::neon_mul_f32(pa, pa, scale_vec.data(), total);
}

inline void fmac_cf32(cf32* out, cf32 scale, const cf32* a, std::size_t n) {
  // Complex fused multiply-add: out += scale * a
  // Use OptMath interleaved complex multiply + add
  if (n < 16) {
    // Scalar for very small arrays (conversion overhead not worth it)
    for (std::size_t i = 0; i < n; ++i) {
      out[i] += scale * a[i];
    }
    return;
  }
  // Broadcast scale to n-element array, then complex mul + add
  thread_local std::vector<cf32> scale_arr, prod;
  scale_arr.assign(n, scale);
  prod.resize(n);
  optmath::neon::neon_complex_mul_interleaved_f32(
    reinterpret_cast<float*>(prod.data()),
    reinterpret_cast<const float*>(scale_arr.data()),
    reinterpret_cast<const float*>(a),
    n);
  // Add prod to out using float-level NEON add (2*n floats)
  optmath::neon::neon_add_f32(
    reinterpret_cast<float*>(out),
    reinterpret_cast<const float*>(out),
    reinterpret_cast<const float*>(prod.data()),
    n * 2);
}

#endif // ARM NEON

// ============================================================================
// CUDA Kernel Bridges (for NVIDIA GPU acceleration)
// These map AdaptiveFiltering's kernel API to OptMathKernels' CUDA functions
// ============================================================================

#ifdef OPTMATH_USE_CUDA

namespace cuda {

// Initialize CUDA context
inline void init(int device_id = 0) {
  optmath::cuda::init(device_id);
}

// Synchronize device
inline void sync() {
  optmath::cuda::synchronize();
}

// Check if CUDA is available
inline bool is_available() {
  return optmath::cuda::is_available();
}

// Get device info
inline optmath::cuda::DeviceInfo get_device_info(int device_id = 0) {
  return optmath::cuda::get_device_info(device_id);
}

// FFT wrapper using OptMath's cuFFT
class CuFFTPlan {
public:
  CuFFTPlan() = default;

  explicit CuFFTPlan(std::size_t nfft) : plan_() {
    plan_.create_1d(nfft, false);  // Forward plan
    inv_plan_.create_1d(nfft, true);  // Inverse plan
  }

  void forward_device(void* d_data) {
    plan_.execute(static_cast<float*>(d_data));
  }

  void inverse_device(void* d_data) {
    inv_plan_.execute(static_cast<float*>(d_data));
  }

private:
  optmath::cuda::CudaFFTPlan plan_;
  optmath::cuda::CudaFFTPlan inv_plan_;
};

// Device memory wrapper
template<typename T>
using DeviceBuffer = optmath::cuda::DeviceBuffer<T>;

// Pinned memory wrapper for fast transfers
template<typename T>
using PinnedBuffer = optmath::cuda::PinnedBuffer<T>;

// Complex multiply on GPU
inline void mul_cf32_device(void* d_out, const void* d_a, const void* d_b, std::size_t n) {
  // Note: OptMath uses SoA format, so this needs adaptation
  // For now, fall back to per-element kernel
  // This could be optimized by adding interleaved complex multiply to OptMathKernels
}

// NLMS filter using OptMath's implementation
inline Eigen::VectorXcf nlms_filter(const Eigen::VectorXcf& surv,
                                     const Eigen::VectorXcf& ref,
                                     int filter_length,
                                     float mu = 0.1f,
                                     float eps = 1e-6f) {
  return optmath::cuda::cuda_nlms_filter(surv, ref, filter_length, mu, eps);
}

} // namespace cuda

#endif // OPTMATH_USE_CUDA

} // namespace optmath_bridge
} // namespace kernels
} // namespace adapt

#endif // ADAPT_USE_OPTMATH
