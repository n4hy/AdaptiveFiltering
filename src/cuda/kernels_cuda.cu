#ifdef ADAPT_HAVE_CUDA

#include "adapt/cuda/cuda_fft.hpp"

#include <cuda_runtime.h>
#include <cuComplex.h>
#include <cub/cub.cuh>
#include <stdexcept>
#include <string>

namespace adapt {
namespace cuda {

// ============================================================================
// Error Checking
// ============================================================================

#define CUDA_CHECK(call) do { \
  cudaError_t err = (call); \
  if (err != cudaSuccess) { \
    throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err) + \
                             " at " + __FILE__ + ":" + std::to_string(__LINE__)); \
  } \
} while(0)

// ============================================================================
// CUDA Kernels
// ============================================================================

// Block size for 1D kernels
constexpr int BLOCK_SIZE = 256;

// Complex multiply kernel: out[i] = a[i] * b[i]
__global__ void kernel_mul_cf32(cuFloatComplex* out,
                                 const cuFloatComplex* a,
                                 const cuFloatComplex* b,
                                 std::size_t n) {
  std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = cuCmulf(a[idx], b[idx]);
  }
}

// Conjugate multiply kernel: out[i] = conj(a[i]) * b[i]
__global__ void kernel_conj_mul_cf32(cuFloatComplex* out,
                                      const cuFloatComplex* a,
                                      const cuFloatComplex* b,
                                      std::size_t n) {
  std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    cuFloatComplex conj_a = cuConjf(a[idx]);
    out[idx] = cuCmulf(conj_a, b[idx]);
  }
}

// Scale kernel: a[i] *= scale
__global__ void kernel_scale_cf32(cuFloatComplex* a, float scale, std::size_t n) {
  std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    a[idx].x *= scale;
    a[idx].y *= scale;
  }
}

// Fused multiply-add kernel: out[i] += scale * a[i]
__global__ void kernel_fmac_cf32(cuFloatComplex* out,
                                  cuFloatComplex scale,
                                  const cuFloatComplex* a,
                                  std::size_t n) {
  std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    cuFloatComplex prod = cuCmulf(scale, a[idx]);
    out[idx] = cuCaddf(out[idx], prod);
  }
}

// Squared magnitude kernel for reduction: |a[i]|^2
__global__ void kernel_norm_squared_cf32(float* out, const cuFloatComplex* a, std::size_t n) {
  std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    float re = a[idx].x;
    float im = a[idx].y;
    out[idx] = re * re + im * im;
  }
}

// Weight update kernel for complex: w[k] += g * conj(corr[k])
__global__ void kernel_weight_update_cf32(cuFloatComplex* weights,
                                           const cuFloatComplex* correlation,
                                           float gain,
                                           std::size_t filter_len,
                                           bool conjugate) {
  std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < filter_len) {
    cuFloatComplex corr = correlation[idx];
    if (conjugate) {
      corr = cuConjf(corr);
    }
    cuFloatComplex delta = make_cuFloatComplex(gain * corr.x, gain * corr.y);
    weights[idx] = cuCaddf(weights[idx], delta);
  }
}

// Weight update kernel for real: w[k] += g * corr[k]
__global__ void kernel_weight_update_f32(float* weights,
                                          const float* correlation,
                                          float gain,
                                          std::size_t filter_len) {
  std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < filter_len) {
    weights[idx] += gain * correlation[idx];
  }
}

// ============================================================================
// Kernel Launch Wrappers
// ============================================================================

void cuda_mul_cf32(void* d_out, const void* d_a, const void* d_b, std::size_t n) {
  int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
  kernel_mul_cf32<<<blocks, BLOCK_SIZE>>>(
    static_cast<cuFloatComplex*>(d_out),
    static_cast<const cuFloatComplex*>(d_a),
    static_cast<const cuFloatComplex*>(d_b),
    n
  );
  CUDA_CHECK(cudaGetLastError());
}

void cuda_conj_mul_cf32(void* d_out, const void* d_a, const void* d_b, std::size_t n) {
  int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
  kernel_conj_mul_cf32<<<blocks, BLOCK_SIZE>>>(
    static_cast<cuFloatComplex*>(d_out),
    static_cast<const cuFloatComplex*>(d_a),
    static_cast<const cuFloatComplex*>(d_b),
    n
  );
  CUDA_CHECK(cudaGetLastError());
}

void cuda_scale_cf32(void* d_a, float scale, std::size_t n) {
  int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
  kernel_scale_cf32<<<blocks, BLOCK_SIZE>>>(
    static_cast<cuFloatComplex*>(d_a),
    scale,
    n
  );
  CUDA_CHECK(cudaGetLastError());
}

void cuda_fmac_cf32(void* d_out, std::complex<float> scale, const void* d_a, std::size_t n) {
  int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
  cuFloatComplex cu_scale = make_cuFloatComplex(scale.real(), scale.imag());
  kernel_fmac_cf32<<<blocks, BLOCK_SIZE>>>(
    static_cast<cuFloatComplex*>(d_out),
    cu_scale,
    static_cast<const cuFloatComplex*>(d_a),
    n
  );
  CUDA_CHECK(cudaGetLastError());
}

// RAII wrapper for CUDA device memory to prevent leaks on exception
struct CudaDevicePtr {
  void* ptr = nullptr;
  CudaDevicePtr() = default;
  explicit CudaDevicePtr(std::size_t bytes) {
    if (bytes > 0) {
      CUDA_CHECK(cudaMalloc(&ptr, bytes));
    }
  }
  ~CudaDevicePtr() { if (ptr) cudaFree(ptr); }
  CudaDevicePtr(const CudaDevicePtr&) = delete;
  CudaDevicePtr& operator=(const CudaDevicePtr&) = delete;
  CudaDevicePtr(CudaDevicePtr&& o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
  CudaDevicePtr& operator=(CudaDevicePtr&& o) noexcept {
    if (this != &o) { if (ptr) cudaFree(ptr); ptr = o.ptr; o.ptr = nullptr; }
    return *this;
  }
  template<typename T> T* as() { return static_cast<T*>(ptr); }
  template<typename T> const T* as() const { return static_cast<const T*>(ptr); }
};

float cuda_sum_norm_cf32(const void* d_a, std::size_t n) {
  // Use RAII wrappers to ensure cleanup on exception
  CudaDevicePtr d_norms_ptr(sizeof(float) * n);
  float* d_norms = d_norms_ptr.as<float>();

  // Compute norm squared for each element
  int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
  kernel_norm_squared_cf32<<<blocks, BLOCK_SIZE>>>(
    d_norms,
    static_cast<const cuFloatComplex*>(d_a),
    n
  );
  CUDA_CHECK(cudaGetLastError());

  // Use CUB for efficient parallel reduction
  CudaDevicePtr d_sum_ptr(sizeof(float));
  float* d_sum = d_sum_ptr.as<float>();

  // Get temp storage size (first call with nullptr)
  void* d_temp_raw = nullptr;
  std::size_t temp_bytes = 0;
  cub::DeviceReduce::Sum(d_temp_raw, temp_bytes, d_norms, d_sum, n);

  // Allocate temp storage
  CudaDevicePtr d_temp_ptr(temp_bytes);

  // Run reduction
  cub::DeviceReduce::Sum(d_temp_ptr.ptr, temp_bytes, d_norms, d_sum, n);
  CUDA_CHECK(cudaGetLastError());

  // Copy result back to host
  float result;
  CUDA_CHECK(cudaMemcpy(&result, d_sum, sizeof(float), cudaMemcpyDeviceToHost));

  // RAII handles cleanup automatically
  return result;
}

// ============================================================================
// Pinned Memory Management
// ============================================================================

void* cuda_malloc_pinned(std::size_t bytes) {
  void* ptr = nullptr;
  CUDA_CHECK(cudaMallocHost(&ptr, bytes));
  return ptr;
}

void cuda_free_pinned(void* ptr) {
  if (ptr) {
    cudaFreeHost(ptr);
  }
}

void cuda_memcpy_h2d_async(void* dst, const void* src, std::size_t bytes, void* stream) {
  cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
  CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, cuda_stream));
}

void cuda_memcpy_d2h_async(void* dst, const void* src, std::size_t bytes, void* stream) {
  cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
  CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, cuda_stream));
}

// ============================================================================
// Weight Update Wrappers
// ============================================================================

void cuda_weight_update_cf32(void* d_weights, const void* d_correlation,
                              float gain, std::size_t filter_len, bool conjugate) {
  int blocks = (filter_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
  kernel_weight_update_cf32<<<blocks, BLOCK_SIZE>>>(
    static_cast<cuFloatComplex*>(d_weights),
    static_cast<const cuFloatComplex*>(d_correlation),
    gain,
    filter_len,
    conjugate
  );
  CUDA_CHECK(cudaGetLastError());
}

void cuda_weight_update_f32(void* d_weights, const void* d_correlation,
                             float gain, std::size_t filter_len) {
  int blocks = (filter_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
  kernel_weight_update_f32<<<blocks, BLOCK_SIZE>>>(
    static_cast<float*>(d_weights),
    static_cast<const float*>(d_correlation),
    gain,
    filter_len
  );
  CUDA_CHECK(cudaGetLastError());
}

} // namespace cuda
} // namespace adapt

#endif // ADAPT_HAVE_CUDA
