#include "adapt/fftw_wrap.hpp"
#include <fftw3.h>
#include <stdexcept>

namespace adapt {

FFTWPlanC::FFTWPlanC(std::size_t nfft) : nfft_(nfft) {
  if (nfft_ == 0) throw std::runtime_error("nfft must be > 0");

  fftwf_complex* buf = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * nfft_);
  if (!buf) throw std::runtime_error("fftwf_malloc failed");

  plan_fwd_ = fftwf_plan_dft_1d((int)nfft_, buf, buf, FFTW_FORWARD, FFTW_MEASURE);
  plan_inv_ = fftwf_plan_dft_1d((int)nfft_, buf, buf, FFTW_BACKWARD, FFTW_MEASURE);

  fftwf_free(buf);

  if (!plan_fwd_ || !plan_inv_) {
    if (plan_fwd_) fftwf_destroy_plan((fftwf_plan)plan_fwd_);
    if (plan_inv_) fftwf_destroy_plan((fftwf_plan)plan_inv_);
    plan_fwd_ = plan_inv_ = nullptr;
    throw std::runtime_error("FFTW plan creation failed");
  }
}

FFTWPlanC::~FFTWPlanC() {
  if (plan_fwd_) fftwf_destroy_plan((fftwf_plan)plan_fwd_);
  if (plan_inv_) fftwf_destroy_plan((fftwf_plan)plan_inv_);
  plan_fwd_ = plan_inv_ = nullptr;
}

FFTWPlanC::FFTWPlanC(FFTWPlanC&& o) noexcept
: nfft_(o.nfft_), plan_fwd_(o.plan_fwd_), plan_inv_(o.plan_inv_) {
  o.nfft_ = 0;
  o.plan_fwd_ = o.plan_inv_ = nullptr;
}

FFTWPlanC& FFTWPlanC::operator=(FFTWPlanC&& o) noexcept {
  if (this == &o) return *this;
  this->~FFTWPlanC();
  nfft_ = o.nfft_;
  plan_fwd_ = o.plan_fwd_;
  plan_inv_ = o.plan_inv_;
  o.nfft_ = 0;
  o.plan_fwd_ = o.plan_inv_ = nullptr;
  return *this;
}

void FFTWPlanC::forward(cplx* inout) {
  fftwf_execute_dft((fftwf_plan)plan_fwd_,
                    (fftwf_complex*)inout,
                    (fftwf_complex*)inout);
}

void FFTWPlanC::inverse(cplx* inout) {
  fftwf_execute_dft((fftwf_plan)plan_inv_,
                    (fftwf_complex*)inout,
                    (fftwf_complex*)inout);
}

} // namespace adapt
