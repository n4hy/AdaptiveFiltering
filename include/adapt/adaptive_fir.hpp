#pragma once
#include "adapt/span.hpp"
#include "adapt/traits.hpp"
#include "adapt/smooth_fft.hpp"
#include "adapt/fftw_wrap.hpp"
#include "adapt/kernels/kernels.hpp"

#include <complex>
#include <cstddef>
#include <stdexcept>
#include <vector>
#include <algorithm>

namespace adapt {

enum class Algorithm {
  LMS,
  NLMS,
  BLOCK_LMS,
  BLOCK_NLMS
};

struct Params {
  float mu = 0.01f;     // step size (must be > 0 for convergence)
  float eps = 1e-6f;    // regularization (must be > 0 for NLMS stability)
  std::size_t max_nfft = 1u << 16; // safety cap (default 65536)

  void validate() const {
    if (mu < 0.0f) throw std::runtime_error("mu must be >= 0");
    if (eps <= 0.0f) throw std::runtime_error("eps must be > 0");
    if (max_nfft == 0) throw std::runtime_error("max_nfft must be > 0");
  }
};

template <typename T>
class AdaptiveFIR {
public:
  using value_type = T;

  AdaptiveFIR(std::size_t filter_len, Algorithm alg, Params p = {})
  : M_(filter_len), alg_(alg), p_(p) {
    if (M_ == 0) throw std::runtime_error("filter_len must be > 0");
    p_.validate();
    w_.assign(M_, T{});
    xhist_.assign(M_, T{});
    xhist_pos_ = 0;
    xvec_buf_.resize(M_);

    if (is_block_alg() && M_ > 32) init_fft_path();
  }

  std::size_t filter_len() const { return M_; }
  Algorithm algorithm() const { return alg_; }
  const std::vector<T>& weights() const { return w_; }

  // Parameter accessors
  float mu() const { return p_.mu; }
  float eps() const { return p_.eps; }
  void set_mu(float mu) {
    if (mu < 0.0f) throw std::runtime_error("mu must be >= 0");
    p_.mu = mu;
  }
  void set_eps(float eps) {
    if (eps <= 0.0f) throw std::runtime_error("eps must be > 0");
    p_.eps = eps;
  }

  void set_weights(const std::vector<T>& w) {
    if (w.size() != M_) throw std::runtime_error("weight size mismatch");
    w_ = w;
    if (fft_enabled_) sync_W_from_w();
  }

  void reset_state() {
    std::fill(w_.begin(), w_.end(), T{});
    std::fill(xhist_.begin(), xhist_.end(), T{});
    xhist_pos_ = 0;
    if (fft_enabled_) {
      std::fill(x_olap_.begin(), x_olap_.end(), T{});
      sync_W_from_w();
    }
  }

  // Unified process: x and d must have same length. y_out optional.
  void process(Span<const T> x, Span<const T> d, Span<T> y_out = Span<T>()) {
    if (x.size() != d.size()) throw std::runtime_error("x and d size mismatch");
    if (!y_out.empty() && y_out.size() != x.size()) throw std::runtime_error("y_out size mismatch");
    if (x.empty()) return;

    switch (alg_) {
      case Algorithm::LMS:
      case Algorithm::NLMS:
        process_samplewise(x, d, y_out);
        break;
      case Algorithm::BLOCK_LMS:
      case Algorithm::BLOCK_NLMS:
        if (M_ <= 32) process_block_time(x, d, y_out);
        else process_block_fft(x, d, y_out);
        break;
      default:
        throw std::runtime_error("unknown algorithm");
    }
  }

private:
  std::size_t M_;
  Algorithm alg_;
  Params p_;

  std::vector<T> w_;            // taps (length M)
  std::vector<T> xhist_;        // circular buffer for sample LMS/NLMS
  std::size_t xhist_pos_;
  std::vector<T> xvec_buf_;     // pre-allocated scratch for xvec (avoids per-sample alloc)

  // FFT path (block algorithms only, M>32)
  bool fft_enabled_ = false;
  std::size_t Nfft_ = 0;
  std::size_t Lblk_ = 0;        // produced per FFT block: L = Nfft - (M-1)
  FFTWPlanC fft_;
  std::vector<T> x_olap_;       // last M-1 samples (time domain)

  using cplx = std::complex<float>;
  std::vector<cplx> U_;         // FFT of input block
  std::vector<cplx> W_;         // FFT of zero-padded weights
  std::vector<cplx> Y_;         // freq-domain product then time-domain output after IFFT
  std::vector<cplx> Epad_;      // padded error FFT buffer

  bool is_block_alg() const {
    return alg_ == Algorithm::BLOCK_LMS || alg_ == Algorithm::BLOCK_NLMS;
  }

  // --- sample LMS/NLMS ---
  // Optimized: replaced modulo with conditional increment for better performance
  void push_sample(const T& xin) {
    xhist_[xhist_pos_] = xin;
    ++xhist_pos_;
    if (xhist_pos_ >= M_) xhist_pos_ = 0;
  }

  // xvec[0] is most recent sample (tap0 multiplies most recent)
  void get_xvec(std::vector<T>& xvec_out) const {
    xvec_out.resize(M_);
    get_xvec_into(xvec_out);
  }

  // Version that assumes xvec_out is already sized to M_ (avoids allocation)
  // Optimized: replaced modulo with conditional decrement for better performance
  void get_xvec_into(std::vector<T>& xvec_out) const {
    // Start at most recent sample (one before current write position)
    std::size_t idx = (xhist_pos_ == 0) ? M_ - 1 : xhist_pos_ - 1;
    for (std::size_t k = 0; k < M_; ++k) {
      xvec_out[k] = xhist_[idx];
      // Decrement with wrap-around (branch-free on modern CPUs with cmov)
      idx = (idx == 0) ? M_ - 1 : idx - 1;
    }
  }

  T dot_wH_x(const std::vector<T>& xvec) const {
    // y = sum conj(w[k]) * xvec[k]  (W^H x)
    // Use SIMD-optimized kernel for complex dot product
    if constexpr (is_complex_v<T>) {
      // For complex: we want conj(w) dot x = sum(conj(w[k]) * x[k])
      // The kernel computes sum(conj(a[k]) * b[k]), so pass w as first arg
      return kernels::dot_product_cf32(w_.data(), xvec.data(), M_);
    } else {
      return kernels::dot_product_f32(w_.data(), xvec.data(), M_);
    }
  }

  void process_samplewise(Span<const T> x, Span<const T> d, Span<T> y_out) {
    for (std::size_t n = 0; n < x.size(); ++n) {
      push_sample(x[n]);
      get_xvec_into(xvec_buf_);

      T y = dot_wH_x(xvec_buf_);
      if (!y_out.empty()) y_out[n] = y;

      T e = d[n] - y;

      float denom = 1.0f;
      if (alg_ == Algorithm::NLMS) {
        // Use SIMD kernel for sum of squared magnitudes
        if constexpr (is_complex_v<T>) {
          denom = p_.eps + kernels::sum_norm_cf32(xvec_buf_.data(), M_);
        } else {
          denom = p_.eps + kernels::sum_squares_f32(xvec_buf_.data(), M_);
        }
      }
      float g = p_.mu / denom;

      // w <- w + g * conj(e) * x
      // Use SIMD kernel for fused multiply-add
      T scale = g * conj_if_needed(e);
      if constexpr (is_complex_v<T>) {
        kernels::fmac_cf32(w_.data(), scale, xvec_buf_.data(), M_);
      } else {
        kernels::fmac_f32(w_.data(), scale, xvec_buf_.data(), M_);
      }
    }
  }

  // --- time-domain block LMS / block NLMS (M <= 32) ---
  // Processes data in blocks of M_ samples, updating weights after each block.
  void process_block_time(Span<const T> x, Span<const T> d, Span<T> y_out) {
    const std::size_t N = x.size();
    std::size_t offset = 0;

    while (offset < N) {
      const std::size_t B = std::min(M_, N - offset);

      // Forward pass: compute outputs and errors for this block using current weights
      std::vector<T> e(B);
      for (std::size_t n = 0; n < B; ++n) {
        push_sample(x[offset + n]);
        get_xvec_into(xvec_buf_);
        T y = dot_wH_x(xvec_buf_);
        e[n] = d[offset + n] - y;
        if (!y_out.empty()) y_out[offset + n] = y;
      }

      // Backward pass: accumulate gradient over the block
      std::vector<T> grad(M_, T{});
      float energy = p_.eps;

      // Snapshot circular buffer state after this block
      std::vector<T> hist = xhist_;
      std::size_t pos = xhist_pos_;

      auto hist_at = [&](std::size_t back) -> T {
        std::size_t idx = (pos + M_ - 1 - (back % M_)) % M_;
        return hist[idx];
      };

      for (std::size_t n = 0; n < B; ++n) {
        for (std::size_t k = 0; k < M_; ++k)
          xvec_buf_[k] = hist_at((B - 1 - n) + k);

        if constexpr (is_complex_v<T>) {
          energy += kernels::sum_norm_cf32(xvec_buf_.data(), M_);
        } else {
          energy += kernels::sum_squares_f32(xvec_buf_.data(), M_);
        }

        T ce = conj_if_needed(e[n]);
        if constexpr (is_complex_v<T>) {
          kernels::fmac_cf32(grad.data(), ce, xvec_buf_.data(), M_);
        } else {
          kernels::fmac_f32(grad.data(), ce, xvec_buf_.data(), M_);
        }
      }

      // Weight update
      float denom = 1.0f;
      if (alg_ == Algorithm::BLOCK_NLMS) denom = energy;
      float g = p_.mu / denom;

      if constexpr (is_complex_v<T>) {
        T gval{g, 0.0f};
        kernels::fmac_cf32(w_.data(), gval, grad.data(), M_);
      } else {
        kernels::fmac_f32(w_.data(), g, grad.data(), M_);
      }

      offset += B;
    }
  }

  // --- FFT overlap-save block algorithms (M > 32) ---
  void init_fft_path() {
    const std::size_t target = 2 * M_;
    Nfft_ = next_smooth_2357(target, p_.max_nfft);
    if (Nfft_ < M_) throw std::runtime_error("Nfft too small");
    Lblk_ = Nfft_ - (M_ - 1);

    fft_ = FFTWPlanC(Nfft_);

    x_olap_.assign(M_ - 1, T{});
    U_.assign(Nfft_, cplx{});
    W_.assign(Nfft_, cplx{});
    Y_.assign(Nfft_, cplx{});
    Epad_.assign(Nfft_, cplx{});

    fft_enabled_ = true;
    sync_W_from_w();
  }

  void sync_W_from_w() {
    std::fill(W_.begin(), W_.end(), cplx{0.0f, 0.0f});
    for (std::size_t k = 0; k < M_; ++k) {
  if constexpr (is_complex_v<T>) {
    // Match time-domain convention y = sum conj(w[k]) * x[n-k]
    auto cw = std::conj(w_[k]);
    W_[k] = cplx{cw.real(), cw.imag()};
  } else {
    W_[k] = cplx{w_[k], 0.0f};
  }
}
    fft_.forward(W_.data());
  }

  void process_block_fft(Span<const T> x, Span<const T> d, Span<T> y_out) {
    std::size_t idx = 0;
    while (idx < x.size()) {
      const std::size_t remain = x.size() - idx;
      const std::size_t L = std::min(Lblk_, remain);

      // u_time = [overlap(M-1), x_block(L), zeros]
      std::fill(U_.begin(), U_.end(), cplx{0.0f, 0.0f});
      for (std::size_t i = 0; i < M_ - 1; ++i) {
        if constexpr (is_complex_v<T>) U_[i] = cplx{x_olap_[i].real(), x_olap_[i].imag()};
        else U_[i] = cplx{x_olap_[i], 0.0f};
      }
      for (std::size_t i = 0; i < L; ++i) {
        if constexpr (is_complex_v<T>) U_[(M_ - 1) + i] = cplx{x[idx + i].real(), x[idx + i].imag()};
        else U_[(M_ - 1) + i] = cplx{x[idx + i], 0.0f};
      }

      // FFT(u)
      fft_.forward(U_.data());

      // Y = W * U (use SIMD kernel)
      kernels::mul_cf32(Y_.data(), W_.data(), U_.data(), Nfft_);

      // IFFT(Y)
      fft_.inverse(Y_.data());
      const float invN = 1.0f / static_cast<float>(Nfft_);
      kernels::scale_inplace_cf32(Y_.data(), invN, Nfft_);

      // error padding
      std::fill(Epad_.begin(), Epad_.end(), cplx{0.0f, 0.0f});
      float block_energy = p_.eps;

      for (std::size_t i = 0; i < L; ++i) {
        cplx yci = Y_[(M_ - 1) + i];
        T y;
        if constexpr (is_complex_v<T>) y = T{yci.real(), yci.imag()};
        else y = yci.real();

        if (!y_out.empty()) y_out[idx + i] = y;

        T ei = d[idx + i] - y;
        cplx eci;
        if constexpr (is_complex_v<T>) eci = cplx{ei.real(), ei.imag()};
        else eci = cplx{ei, 0.0f};

        Epad_[(M_ - 1) + i] = eci;

        block_energy += abs2(x[idx + i]);
      }

      // corr = IFFT( conj(U) * FFT(Epad) )
      fft_.forward(Epad_.data());
      kernels::conj_mul_cf32(Epad_.data(), U_.data(), Epad_.data(), Nfft_);
      fft_.inverse(Epad_.data());
      kernels::scale_inplace_cf32(Epad_.data(), invN, Nfft_);

      float denom = 1.0f;
      if (alg_ == Algorithm::BLOCK_NLMS) denom = block_energy;
      float g = p_.mu / denom;

      // update first M taps
      for (std::size_t k = 0; k < M_; ++k) {
  if constexpr (is_complex_v<T>) {
    // Epad_[k] corresponds to v-update correlation (v = conj(w)).
    // To update w consistently with w += mu * conj(e) * x, conjugate the correlation.
    auto delta = std::conj(Epad_[k]);
    w_[k] += g * T{delta.real(), delta.imag()};
  } else {
    w_[k] += g * Epad_[k].real();
  }
}

      sync_W_from_w();

      // update overlap: last M-1 of [old_overlap, x_block]
      // Optimized: shift in-place without intermediate vector
      if (M_ > 1) {
        const std::size_t need = M_ - 1;
        const std::size_t total = need + L;
        if (L >= need) {
          // All overlap comes from the new block
          for (std::size_t i = 0; i < need; ++i) {
            x_olap_[i] = x[idx + L - need + i];
          }
        } else {
          // Shift old overlap left, append new data
          std::size_t from_old = need - L;
          for (std::size_t i = 0; i < from_old; ++i) {
            x_olap_[i] = x_olap_[L + i];
          }
          for (std::size_t i = 0; i < L; ++i) {
            x_olap_[from_old + i] = x[idx + i];
          }
        }
      }

      // maintain sample history for algorithm switching consistency
      for (std::size_t i = 0; i < L; ++i) push_sample(x[idx + i]);

      idx += L;
    }
  }
};

} // namespace adapt
