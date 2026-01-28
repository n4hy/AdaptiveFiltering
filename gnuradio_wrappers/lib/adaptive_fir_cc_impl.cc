#include <my_adapt/adaptive_fir_cc.h>
#include "adapt/adaptive_fir.hpp"
#include <gnuradio/io_signature.h>
#include <stdexcept>
#include <vector>

namespace gr { namespace my_adapt {

class adaptive_fir_cc_impl final : public adaptive_fir_cc {
public:
  adaptive_fir_cc_impl(std::size_t fl, int alg, float mu, float eps,
                       output_mode_t mode, std::size_t max_nfft)
  : gr::sync_block("adaptive_fir_cc",
                   gr::io_signature::make(2,2,sizeof(gr_complex)),
                   gr::io_signature::make(1,1,sizeof(gr_complex))),
    mode_(mode), filter_len_(fl) {
    params_.mu = mu;
    params_.eps = eps;
    params_.max_nfft = max_nfft;
    af_ = std::make_unique<adapt::AdaptiveFIR<gr_complex>>(filter_len_, to_alg(alg), params_);
  }

  void set_algorithm(int alg) override {
    auto w = af_->weights();
    af_ = std::make_unique<adapt::AdaptiveFIR<gr_complex>>(filter_len_, to_alg(alg), params_);
    af_->set_weights(w);
  }
  void set_mu(float mu) override { params_.mu = mu; af_->set_mu(mu); }
  void set_eps(float eps) override { params_.eps = eps; af_->set_eps(eps); }
  void set_output_mode(output_mode_t m) override { mode_ = m; }

  int work(int noutput_items,
           gr_vector_const_void_star& input_items,
           gr_vector_void_star& output_items) override {
    const auto* x = static_cast<const gr_complex*>(input_items[0]);
    const auto* d = static_cast<const gr_complex*>(input_items[1]);
    auto* out = static_cast<gr_complex*>(output_items[0]);

    if (mode_ == output_mode_t::OUTPUT_Y) {
      af_->process(adapt::Span<const gr_complex>((gr_complex*)x, (std::size_t)noutput_items),
                   adapt::Span<const gr_complex>((gr_complex*)d, (std::size_t)noutput_items),
                   adapt::Span<gr_complex>(out, (std::size_t)noutput_items));
    } else {
      ybuf_.resize((std::size_t)noutput_items);
      af_->process(adapt::Span<const gr_complex>((gr_complex*)x, (std::size_t)noutput_items),
                   adapt::Span<const gr_complex>((gr_complex*)d, (std::size_t)noutput_items),
                   adapt::Span<gr_complex>(ybuf_.data(), (std::size_t)noutput_items));
      for (int i = 0; i < noutput_items; ++i) out[i] = d[i] - ybuf_[(std::size_t)i];
    }
    return noutput_items;
  }

  static adapt::Algorithm to_alg(int a) {
    switch (a) {
      case 0: return adapt::Algorithm::LMS;
      case 1: return adapt::Algorithm::NLMS;
      case 2: return adapt::Algorithm::BLOCK_LMS;
      case 3: return adapt::Algorithm::BLOCK_NLMS;
      default: throw std::invalid_argument("adaptive_fir_cc: invalid algorithm");
    }
  }

private:
  output_mode_t mode_;
  std::size_t filter_len_;
  adapt::Params params_;
  std::unique_ptr<adapt::AdaptiveFIR<gr_complex>> af_;
  std::vector<gr_complex> ybuf_;
};

adaptive_fir_cc::sptr adaptive_fir_cc::make(std::size_t fl, int alg, float mu, float eps,
                                            output_mode_t mode, std::size_t max_nfft) {
  return std::make_shared<adaptive_fir_cc_impl>(fl, alg, mu, eps, mode, max_nfft);
}

}} // namespace gr::my_adapt
