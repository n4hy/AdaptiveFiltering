#pragma once

#ifdef ADAPT_HAVE_CUDA

#include <complex>
#include <cstddef>
#include <memory>

namespace adapt {
namespace cuda {

// Forward declarations
class CuFFTPlanImpl;

// ============================================================================
// CUDA FFT Plan Wrapper
// Provides GPU-accelerated FFT using cuFFT
// ============================================================================
class CuFFTPlan {
public:
  using cplx = std::complex<float>;

  CuFFTPlan();
  explicit CuFFTPlan(std::size_t nfft);
  ~CuFFTPlan();

  // Non-copyable
  CuFFTPlan(const CuFFTPlan&) = delete;
  CuFFTPlan& operator=(const CuFFTPlan&) = delete;

  // Movable
  CuFFTPlan(CuFFTPlan&&) noexcept;
  CuFFTPlan& operator=(CuFFTPlan&&) noexcept;

  std::size_t nfft() const;

  // Host-to-device, FFT, device-to-host (synchronous)
  void forward(cplx* host_inout);
  void inverse(cplx* host_inout);

  // Asynchronous versions that work with device memory
  void forward_device(void* device_inout);
  void inverse_device(void* device_inout);

  // Get raw device buffer pointer (for chaining operations)
  void* device_buffer();

  // Copy host data to device buffer
  void upload(const cplx* host_data);

  // Copy device buffer to host
  void download(cplx* host_data);

  // Synchronize (wait for GPU operations to complete)
  void sync();

private:
  std::unique_ptr<CuFFTPlanImpl> impl_;
};

// ============================================================================
// CUDA Kernel Operations
// GPU-accelerated element-wise operations for frequency-domain processing
// ============================================================================

// Complex multiply: out[i] = a[i] * b[i]
void cuda_mul_cf32(void* d_out, const void* d_a, const void* d_b, std::size_t n);

// Conjugate multiply: out[i] = conj(a[i]) * b[i]
void cuda_conj_mul_cf32(void* d_out, const void* d_a, const void* d_b, std::size_t n);

// Scale in place: a[i] *= scale
void cuda_scale_cf32(void* d_a, float scale, std::size_t n);

// Fused multiply-add: out[i] += scale * a[i]
void cuda_fmac_cf32(void* d_out, std::complex<float> scale, const void* d_a, std::size_t n);

// Sum of squared magnitudes: returns sum(|a[i]|^2)
float cuda_sum_norm_cf32(const void* d_a, std::size_t n);

// ============================================================================
// CUDA Memory Management
// ============================================================================

// Allocate device memory
void* cuda_malloc(std::size_t bytes);

// Free device memory
void cuda_free(void* ptr);

// Copy host to device
void cuda_memcpy_h2d(void* dst, const void* src, std::size_t bytes);

// Copy device to host
void cuda_memcpy_d2h(void* dst, const void* src, std::size_t bytes);

// Allocate pinned (page-locked) host memory for faster transfers
void* cuda_malloc_pinned(std::size_t bytes);

// Free pinned host memory
void cuda_free_pinned(void* ptr);

// Async copy host to device (requires pinned memory)
void cuda_memcpy_h2d_async(void* dst, const void* src, std::size_t bytes, void* stream = nullptr);

// Async copy device to host (requires pinned memory)
void cuda_memcpy_d2h_async(void* dst, const void* src, std::size_t bytes, void* stream = nullptr);

// ============================================================================
// CUDA Weight Update Kernels (for GPU-accelerated NLMS)
// ============================================================================

// GPU weight update: w[k] += g * conj(corr[k]) for complex weights
// Used for NLMS/BLOCK_NLMS when filter length is large enough to benefit from GPU
void cuda_weight_update_cf32(void* d_weights, const void* d_correlation,
                              float gain, std::size_t filter_len, bool conjugate = true);

// GPU weight update for real weights: w[k] += g * corr[k]
void cuda_weight_update_f32(void* d_weights, const void* d_correlation,
                             float gain, std::size_t filter_len);

// ============================================================================
// CUDA Device Info
// ============================================================================

struct CudaDeviceInfo {
  int device_id;
  char name[256];
  int compute_major;
  int compute_minor;
  std::size_t total_memory;
  int multiprocessor_count;
  int max_threads_per_block;
  bool supports_managed_memory;
};

bool cuda_get_device_info(CudaDeviceInfo& info, int device_id = 0);
int cuda_get_device_count();

} // namespace cuda
} // namespace adapt

#endif // ADAPT_HAVE_CUDA
