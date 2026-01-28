#ifdef ADAPT_HAVE_CUDA

#include "adapt/cuda/cuda_fft.hpp"

#include <cuda_runtime.h>
#include <cufft.h>
#include <stdexcept>
#include <string>

namespace adapt {
namespace cuda {

// ============================================================================
// Error Checking Helpers
// ============================================================================

#define CUDA_CHECK(call) do { \
  cudaError_t err = (call); \
  if (err != cudaSuccess) { \
    throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err) + \
                             " at " + __FILE__ + ":" + std::to_string(__LINE__)); \
  } \
} while(0)

#define CUFFT_CHECK(call) do { \
  cufftResult err = (call); \
  if (err != CUFFT_SUCCESS) { \
    throw std::runtime_error(std::string("cuFFT error: ") + std::to_string(err) + \
                             " at " + __FILE__ + ":" + std::to_string(__LINE__)); \
  } \
} while(0)

// ============================================================================
// CuFFTPlan Implementation
// ============================================================================

class CuFFTPlanImpl {
public:
  std::size_t nfft;
  cufftHandle plan_fwd;
  cufftHandle plan_inv;
  cufftComplex* d_buffer;  // Device buffer
  cudaStream_t stream;

  CuFFTPlanImpl(std::size_t n) : nfft(n), d_buffer(nullptr), stream(nullptr) {
    // Create CUDA stream for async operations
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Allocate device buffer
    CUDA_CHECK(cudaMalloc(&d_buffer, sizeof(cufftComplex) * nfft));

    // Create cuFFT plans
    CUFFT_CHECK(cufftPlan1d(&plan_fwd, static_cast<int>(nfft), CUFFT_C2C, 1));
    CUFFT_CHECK(cufftPlan1d(&plan_inv, static_cast<int>(nfft), CUFFT_C2C, 1));

    // Associate plans with stream
    CUFFT_CHECK(cufftSetStream(plan_fwd, stream));
    CUFFT_CHECK(cufftSetStream(plan_inv, stream));
  }

  ~CuFFTPlanImpl() {
    if (plan_fwd) cufftDestroy(plan_fwd);
    if (plan_inv) cufftDestroy(plan_inv);
    if (d_buffer) cudaFree(d_buffer);
    if (stream) cudaStreamDestroy(stream);
  }
};

// ============================================================================
// CuFFTPlan Public Interface
// ============================================================================

CuFFTPlan::CuFFTPlan() : impl_(nullptr) {}

CuFFTPlan::CuFFTPlan(std::size_t nfft) : impl_(std::make_unique<CuFFTPlanImpl>(nfft)) {}

CuFFTPlan::~CuFFTPlan() = default;

CuFFTPlan::CuFFTPlan(CuFFTPlan&&) noexcept = default;
CuFFTPlan& CuFFTPlan::operator=(CuFFTPlan&&) noexcept = default;

std::size_t CuFFTPlan::nfft() const {
  return impl_ ? impl_->nfft : 0;
}

void CuFFTPlan::forward(cplx* host_inout) {
  if (!impl_) throw std::runtime_error("CuFFTPlan not initialized");

  // Upload to device
  CUDA_CHECK(cudaMemcpyAsync(impl_->d_buffer, host_inout,
                              sizeof(cufftComplex) * impl_->nfft,
                              cudaMemcpyHostToDevice, impl_->stream));

  // Execute FFT
  CUFFT_CHECK(cufftExecC2C(impl_->plan_fwd, impl_->d_buffer, impl_->d_buffer, CUFFT_FORWARD));

  // Download from device
  CUDA_CHECK(cudaMemcpyAsync(host_inout, impl_->d_buffer,
                              sizeof(cufftComplex) * impl_->nfft,
                              cudaMemcpyDeviceToHost, impl_->stream));

  // Synchronize
  CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
}

void CuFFTPlan::inverse(cplx* host_inout) {
  if (!impl_) throw std::runtime_error("CuFFTPlan not initialized");

  // Upload to device
  CUDA_CHECK(cudaMemcpyAsync(impl_->d_buffer, host_inout,
                              sizeof(cufftComplex) * impl_->nfft,
                              cudaMemcpyHostToDevice, impl_->stream));

  // Execute inverse FFT
  CUFFT_CHECK(cufftExecC2C(impl_->plan_inv, impl_->d_buffer, impl_->d_buffer, CUFFT_INVERSE));

  // Download from device
  CUDA_CHECK(cudaMemcpyAsync(host_inout, impl_->d_buffer,
                              sizeof(cufftComplex) * impl_->nfft,
                              cudaMemcpyDeviceToHost, impl_->stream));

  // Synchronize
  CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
}

void CuFFTPlan::forward_device(void* device_inout) {
  if (!impl_) throw std::runtime_error("CuFFTPlan not initialized");
  CUFFT_CHECK(cufftExecC2C(impl_->plan_fwd,
                           static_cast<cufftComplex*>(device_inout),
                           static_cast<cufftComplex*>(device_inout),
                           CUFFT_FORWARD));
}

void CuFFTPlan::inverse_device(void* device_inout) {
  if (!impl_) throw std::runtime_error("CuFFTPlan not initialized");
  CUFFT_CHECK(cufftExecC2C(impl_->plan_inv,
                           static_cast<cufftComplex*>(device_inout),
                           static_cast<cufftComplex*>(device_inout),
                           CUFFT_INVERSE));
}

void* CuFFTPlan::device_buffer() {
  return impl_ ? impl_->d_buffer : nullptr;
}

void CuFFTPlan::upload(const cplx* host_data) {
  if (!impl_) throw std::runtime_error("CuFFTPlan not initialized");
  CUDA_CHECK(cudaMemcpyAsync(impl_->d_buffer, host_data,
                              sizeof(cufftComplex) * impl_->nfft,
                              cudaMemcpyHostToDevice, impl_->stream));
}

void CuFFTPlan::download(cplx* host_data) {
  if (!impl_) throw std::runtime_error("CuFFTPlan not initialized");
  CUDA_CHECK(cudaMemcpyAsync(host_data, impl_->d_buffer,
                              sizeof(cufftComplex) * impl_->nfft,
                              cudaMemcpyDeviceToHost, impl_->stream));
}

void CuFFTPlan::sync() {
  if (impl_ && impl_->stream) {
    CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
  }
}

// ============================================================================
// CUDA Memory Management
// ============================================================================

void* cuda_malloc(std::size_t bytes) {
  void* ptr = nullptr;
  CUDA_CHECK(cudaMalloc(&ptr, bytes));
  return ptr;
}

void cuda_free(void* ptr) {
  if (ptr) cudaFree(ptr);
}

void cuda_memcpy_h2d(void* dst, const void* src, std::size_t bytes) {
  CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

void cuda_memcpy_d2h(void* dst, const void* src, std::size_t bytes) {
  CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

// ============================================================================
// CUDA Device Info
// ============================================================================

bool cuda_get_device_info(CudaDeviceInfo& info, int device_id) {
  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess || device_id >= count) {
    return false;
  }

  cudaDeviceProp prop;
  err = cudaGetDeviceProperties(&prop, device_id);
  if (err != cudaSuccess) {
    return false;
  }

  info.device_id = device_id;
  std::strncpy(info.name, prop.name, sizeof(info.name) - 1);
  info.name[sizeof(info.name) - 1] = '\0';
  info.compute_major = prop.major;
  info.compute_minor = prop.minor;
  info.total_memory = prop.totalGlobalMem;
  info.multiprocessor_count = prop.multiProcessorCount;
  info.max_threads_per_block = prop.maxThreadsPerBlock;
  info.supports_managed_memory = prop.managedMemory;

  return true;
}

int cuda_get_device_count() {
  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  return (err == cudaSuccess) ? count : 0;
}

} // namespace cuda
} // namespace adapt

#endif // ADAPT_HAVE_CUDA
