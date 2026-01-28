#pragma once

#ifdef ADAPT_HAVE_CUDA

#include "adapt/adaptive_fir.hpp"
#include "adapt/cuda/cuda_fft.hpp"

#include <complex>
#include <cstddef>
#include <vector>

namespace adapt {
namespace cuda {

// ============================================================================
// CUDA-Accelerated Adaptive FIR Filter
// Uses GPU for FFT overlap-save convolution and weight updates
// Falls back to CPU for small filters or when CUDA is unavailable
// ============================================================================

template <typename T>
class AdaptiveFIRCuda {
public:
  using value_type = T;
  using cplx = std::complex<float>;

  AdaptiveFIRCuda(std::size_t filter_len, Algorithm alg, Params p = {})
  : M_(filter_len), alg_(alg), p_(p), cpu_filter_(filter_len, alg, p) {
    if (M_ == 0) throw std::runtime_error("filter_len must be > 0");

    // Use GPU acceleration for large block FFT filters
    use_gpu_ = is_block_alg() && M_ > gpu_threshold_;

    if (use_gpu_) {
      init_gpu_resources();
    }
  }

  std::size_t filter_len() const { return M_; }
  Algorithm algorithm() const { return alg_; }
  const std::vector<T>& weights() const { return cpu_filter_.weights(); }

  float mu() const { return p_.mu; }
  float eps() const { return p_.eps; }
  void set_mu(float mu) { p_.mu = mu; cpu_filter_.set_mu(mu); }
  void set_eps(float eps) { p_.eps = eps; cpu_filter_.set_eps(eps); }

  void set_weights(const std::vector<T>& w) {
    cpu_filter_.set_weights(w);
    if (use_gpu_) {
      sync_weights_to_gpu();
    }
  }

  void reset_state() {
    cpu_filter_.reset_state();
    if (use_gpu_) {
      // Reset GPU overlap buffer
      std::fill(h_x_olap_.begin(), h_x_olap_.end(), T{});
    }
  }

  // Process input through the adaptive filter
  void process(Span<const T> x, Span<const T> d, Span<T> y_out = Span<T>()) {
    if (use_gpu_ && x.size() >= min_gpu_block_) {
      process_gpu(x, d, y_out);
    } else {
      cpu_filter_.process(x, d, y_out);
    }
  }

  // Check if GPU is being used
  bool is_using_gpu() const { return use_gpu_; }

  // Get GPU device info
  static bool get_device_info(CudaDeviceInfo& info) {
    return cuda_get_device_info(info);
  }

private:
  std::size_t M_;
  Algorithm alg_;
  Params p_;

  // CPU fallback filter
  AdaptiveFIR<T> cpu_filter_;

  // GPU resources
  bool use_gpu_ = false;
  std::size_t Nfft_ = 0;
  std::size_t Lblk_ = 0;

  CuFFTPlan gpu_fft_;

  // Device memory pointers
  void* d_U_ = nullptr;      // FFT of input block
  void* d_W_ = nullptr;      // FFT of weights
  void* d_Y_ = nullptr;      // FFT product / output
  void* d_Epad_ = nullptr;   // FFT of error

  // Host buffers (pinned memory would be better for async)
  std::vector<T> h_x_olap_;  // Overlap buffer
  std::vector<cplx> h_U_;
  std::vector<cplx> h_W_;
  std::vector<cplx> h_Y_;
  std::vector<cplx> h_Epad_;

  // Thresholds
  static constexpr std::size_t gpu_threshold_ = 64;      // Minimum filter length for GPU
  static constexpr std::size_t min_gpu_block_ = 256;     // Minimum block size for GPU

  bool is_block_alg() const {
    return alg_ == Algorithm::BLOCK_LMS || alg_ == Algorithm::BLOCK_NLMS;
  }

  void init_gpu_resources() {
    // Compute FFT size
    const std::size_t target = 2 * M_;
    Nfft_ = next_smooth_2357(target, p_.max_nfft);
    if (Nfft_ < M_) throw std::runtime_error("Nfft too small");
    Lblk_ = Nfft_ - (M_ - 1);

    // Create GPU FFT plan
    gpu_fft_ = CuFFTPlan(Nfft_);

    // Allocate device memory
    const std::size_t buf_size = sizeof(cplx) * Nfft_;
    d_U_ = cuda_malloc(buf_size);
    d_W_ = cuda_malloc(buf_size);
    d_Y_ = cuda_malloc(buf_size);
    d_Epad_ = cuda_malloc(buf_size);

    // Allocate host buffers
    h_x_olap_.assign(M_ - 1, T{});
    h_U_.resize(Nfft_);
    h_W_.resize(Nfft_);
    h_Y_.resize(Nfft_);
    h_Epad_.resize(Nfft_);

    // Sync initial weights
    sync_weights_to_gpu();
  }

  void sync_weights_to_gpu() {
    if (!use_gpu_) return;

    const auto& w = cpu_filter_.weights();

    // Zero-pad and FFT weights
    std::fill(h_W_.begin(), h_W_.end(), cplx{0.0f, 0.0f});
    for (std::size_t k = 0; k < M_; ++k) {
      if constexpr (is_complex_v<T>) {
        auto cw = std::conj(w[k]);
        h_W_[k] = cplx{cw.real(), cw.imag()};
      } else {
        h_W_[k] = cplx{w[k], 0.0f};
      }
    }

    // Upload and FFT on GPU
    cuda_memcpy_h2d(d_W_, h_W_.data(), sizeof(cplx) * Nfft_);
    gpu_fft_.forward_device(d_W_);
  }

  void process_gpu(Span<const T> x, Span<const T> d, Span<T> y_out) {
    std::size_t idx = 0;

    while (idx < x.size()) {
      const std::size_t remain = x.size() - idx;
      const std::size_t L = std::min(Lblk_, remain);

      // Build input block with overlap
      std::fill(h_U_.begin(), h_U_.end(), cplx{0.0f, 0.0f});

      // Copy overlap
      for (std::size_t i = 0; i < M_ - 1; ++i) {
        if constexpr (is_complex_v<T>) {
          h_U_[i] = cplx{h_x_olap_[i].real(), h_x_olap_[i].imag()};
        } else {
          h_U_[i] = cplx{h_x_olap_[i], 0.0f};
        }
      }

      // Copy new input
      for (std::size_t i = 0; i < L; ++i) {
        if constexpr (is_complex_v<T>) {
          h_U_[(M_ - 1) + i] = cplx{x[idx + i].real(), x[idx + i].imag()};
        } else {
          h_U_[(M_ - 1) + i] = cplx{x[idx + i], 0.0f};
        }
      }

      // Upload and FFT input
      cuda_memcpy_h2d(d_U_, h_U_.data(), sizeof(cplx) * Nfft_);
      gpu_fft_.forward_device(d_U_);

      // Y = W * U on GPU
      cuda_mul_cf32(d_Y_, d_W_, d_U_, Nfft_);

      // IFFT(Y)
      gpu_fft_.inverse_device(d_Y_);
      const float invN = 1.0f / static_cast<float>(Nfft_);
      cuda_scale_cf32(d_Y_, invN, Nfft_);

      // Download Y
      cuda_memcpy_d2h(h_Y_.data(), d_Y_, sizeof(cplx) * Nfft_);

      // Compute error and build error padding
      std::fill(h_Epad_.begin(), h_Epad_.end(), cplx{0.0f, 0.0f});
      float block_energy = p_.eps;

      for (std::size_t i = 0; i < L; ++i) {
        cplx yci = h_Y_[(M_ - 1) + i];
        T y;
        if constexpr (is_complex_v<T>) {
          y = T{yci.real(), yci.imag()};
        } else {
          y = yci.real();
        }

        if (!y_out.empty()) y_out[idx + i] = y;

        T ei = d[idx + i] - y;
        cplx eci;
        if constexpr (is_complex_v<T>) {
          eci = cplx{ei.real(), ei.imag()};
        } else {
          eci = cplx{ei, 0.0f};
        }

        h_Epad_[(M_ - 1) + i] = eci;
        block_energy += abs2(x[idx + i]);
      }

      // Upload error, FFT, correlate on GPU
      cuda_memcpy_h2d(d_Epad_, h_Epad_.data(), sizeof(cplx) * Nfft_);
      gpu_fft_.forward_device(d_Epad_);
      cuda_conj_mul_cf32(d_Epad_, d_U_, d_Epad_, Nfft_);
      gpu_fft_.inverse_device(d_Epad_);
      cuda_scale_cf32(d_Epad_, invN, Nfft_);

      // Download correlation
      cuda_memcpy_d2h(h_Epad_.data(), d_Epad_, sizeof(cplx) * Nfft_);

      // Update weights on CPU (could also be done on GPU for very large M)
      float denom = 1.0f;
      if (alg_ == Algorithm::BLOCK_NLMS) denom = block_energy;
      float g = p_.mu / denom;

      std::vector<T> w_update = cpu_filter_.weights();
      for (std::size_t k = 0; k < M_; ++k) {
        if constexpr (is_complex_v<T>) {
          auto delta = std::conj(h_Epad_[k]);
          w_update[k] += g * T{delta.real(), delta.imag()};
        } else {
          w_update[k] += g * h_Epad_[k].real();
        }
      }
      cpu_filter_.set_weights(w_update);

      // Sync updated weights to GPU
      sync_weights_to_gpu();

      // Update overlap buffer
      if (M_ > 1) {
        std::vector<T> u_time;
        u_time.reserve((M_ - 1) + L);
        for (std::size_t i = 0; i < M_ - 1; ++i) u_time.push_back(h_x_olap_[i]);
        for (std::size_t i = 0; i < L; ++i) u_time.push_back(x[idx + i]);

        const std::size_t need = M_ - 1;
        for (std::size_t i = 0; i < need; ++i) {
          h_x_olap_[i] = u_time[u_time.size() - need + i];
        }
      }

      idx += L;
    }
  }

public:
  ~AdaptiveFIRCuda() {
    if (d_U_) cuda_free(d_U_);
    if (d_W_) cuda_free(d_W_);
    if (d_Y_) cuda_free(d_Y_);
    if (d_Epad_) cuda_free(d_Epad_);
  }

  // Non-copyable
  AdaptiveFIRCuda(const AdaptiveFIRCuda&) = delete;
  AdaptiveFIRCuda& operator=(const AdaptiveFIRCuda&) = delete;

  // Movable
  AdaptiveFIRCuda(AdaptiveFIRCuda&& other) noexcept
  : M_(other.M_), alg_(other.alg_), p_(other.p_),
    cpu_filter_(std::move(other.cpu_filter_)),
    use_gpu_(other.use_gpu_), Nfft_(other.Nfft_), Lblk_(other.Lblk_),
    gpu_fft_(std::move(other.gpu_fft_)),
    d_U_(other.d_U_), d_W_(other.d_W_), d_Y_(other.d_Y_), d_Epad_(other.d_Epad_),
    h_x_olap_(std::move(other.h_x_olap_)),
    h_U_(std::move(other.h_U_)), h_W_(std::move(other.h_W_)),
    h_Y_(std::move(other.h_Y_)), h_Epad_(std::move(other.h_Epad_)) {
    other.d_U_ = other.d_W_ = other.d_Y_ = other.d_Epad_ = nullptr;
    other.use_gpu_ = false;
  }

  AdaptiveFIRCuda& operator=(AdaptiveFIRCuda&& other) noexcept {
    if (this != &other) {
      // Clean up current resources
      if (d_U_) cuda_free(d_U_);
      if (d_W_) cuda_free(d_W_);
      if (d_Y_) cuda_free(d_Y_);
      if (d_Epad_) cuda_free(d_Epad_);

      // Move from other
      M_ = other.M_;
      alg_ = other.alg_;
      p_ = other.p_;
      cpu_filter_ = std::move(other.cpu_filter_);
      use_gpu_ = other.use_gpu_;
      Nfft_ = other.Nfft_;
      Lblk_ = other.Lblk_;
      gpu_fft_ = std::move(other.gpu_fft_);
      d_U_ = other.d_U_;
      d_W_ = other.d_W_;
      d_Y_ = other.d_Y_;
      d_Epad_ = other.d_Epad_;
      h_x_olap_ = std::move(other.h_x_olap_);
      h_U_ = std::move(other.h_U_);
      h_W_ = std::move(other.h_W_);
      h_Y_ = std::move(other.h_Y_);
      h_Epad_ = std::move(other.h_Epad_);

      other.d_U_ = other.d_W_ = other.d_Y_ = other.d_Epad_ = nullptr;
      other.use_gpu_ = false;
    }
    return *this;
  }
};

} // namespace cuda
} // namespace adapt

#endif // ADAPT_HAVE_CUDA
