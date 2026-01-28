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

float cuda_sum_norm_cf32(const void* d_a, std::size_t n) {
  // Allocate temporary buffer for norm squared values
  float* d_norms = nullptr;
  CUDA_CHECK(cudaMalloc(&d_norms, sizeof(float) * n));

  // Compute norm squared for each element
  int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
  kernel_norm_squared_cf32<<<blocks, BLOCK_SIZE>>>(
    d_norms,
    static_cast<const cuFloatComplex*>(d_a),
    n
  );
  CUDA_CHECK(cudaGetLastError());

  // Use CUB for efficient parallel reduction
  void* d_temp = nullptr;
  std::size_t temp_bytes = 0;
  float* d_sum = nullptr;

  CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));

  // Get temp storage size
  cub::DeviceReduce::Sum(d_temp, temp_bytes, d_norms, d_sum, n);
  CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));

  // Run reduction
  cub::DeviceReduce::Sum(d_temp, temp_bytes, d_norms, d_sum, n);
  CUDA_CHECK(cudaGetLastError());

  // Copy result back to host
  float result;
  CUDA_CHECK(cudaMemcpy(&result, d_sum, sizeof(float), cudaMemcpyDeviceToHost));

  // Cleanup
  cudaFree(d_temp);
  cudaFree(d_sum);
  cudaFree(d_norms);

  return result;
}

} // namespace cuda
} // namespace adapt

#endif // ADAPT_HAVE_CUDA
