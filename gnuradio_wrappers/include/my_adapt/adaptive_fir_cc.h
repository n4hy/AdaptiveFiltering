#pragma once
#include <gnuradio/sync_block.h>
#include <gnuradio/gr_complex.h>
#include <memory>
#include <cstdint>

namespace gr { namespace my_adapt {

class adaptive_fir_cc : public gr::sync_block {
public:
  using sptr = std::shared_ptr<adaptive_fir_cc>;
  enum class output_mode_t : std::uint8_t { OUTPUT_Y=0, OUTPUT_E=1 };

  static sptr make(std::size_t filter_len,
                   int algorithm,   // 0=LMS,1=NLMS,2=BLOCK_LMS,3=BLOCK_NLMS
                   float mu,
                   float eps,
                   output_mode_t mode = output_mode_t::OUTPUT_E,
                   std::size_t max_nfft = (1u<<16));

  virtual void set_algorithm(int algorithm) = 0;
  virtual void set_mu(float mu) = 0;
  virtual void set_eps(float eps) = 0;
  virtual void set_output_mode(output_mode_t mode) = 0;
};

}} // namespace gr::my_adapt
