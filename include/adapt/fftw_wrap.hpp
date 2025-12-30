#pragma once
#include <complex>
#include <cstddef>

namespace adapt {

// Simple RAII wrapper for 1D complex FFT using fftwf.
class FFTWPlanC {
public:
  using cplx = std::complex<float>;

  FFTWPlanC() = default;
  explicit FFTWPlanC(std::size_t nfft);
  ~FFTWPlanC();

  FFTWPlanC(const FFTWPlanC&) = delete;
  FFTWPlanC& operator=(const FFTWPlanC&) = delete;

  FFTWPlanC(FFTWPlanC&&) noexcept;
  FFTWPlanC& operator=(FFTWPlanC&&) noexcept;

  std::size_t nfft() const { return nfft_; }

  // In-place forward/inverse (inverse is unnormalized; caller scales by 1/n).
  void forward(cplx* inout);
  void inverse(cplx* inout);

private:
  std::size_t nfft_ = 0;
  void* plan_fwd_ = nullptr;
  void* plan_inv_ = nullptr;
};

} // namespace adapt
