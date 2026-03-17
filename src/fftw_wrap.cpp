#include "adapt/fftw_wrap.hpp"
#include <fftw3.h>
#include <stdexcept>
#include <mutex>
#include <cstdlib>
#include <string>

namespace adapt {

// FFTW planner is not thread-safe by default. We protect plan creation/destruction
// with a global mutex. This is the recommended approach per FFTW documentation.
namespace {
  std::mutex& get_fftw_mutex() {
    static std::mutex mtx;
    return mtx;
  }

  // Get wisdom file path (in user's home directory)
  std::string get_wisdom_path() {
    const char* home = std::getenv("HOME");
    if (home) {
      return std::string(home) + "/.adapt_fftw_wisdom";
    }
    // Fallback to current directory if HOME not set
    return ".adapt_fftw_wisdom";
  }

  // Track whether wisdom has been loaded (to avoid repeated file I/O)
  bool& wisdom_loaded() {
    static bool loaded = false;
    return loaded;
  }

  // Import wisdom from file (called once at startup)
  void import_wisdom() {
    if (wisdom_loaded()) return;

    std::string path = get_wisdom_path();
    // fftwf_import_wisdom_from_filename returns 0 on failure, non-zero on success
    // It's OK if the file doesn't exist - just means no cached wisdom
    fftwf_import_wisdom_from_filename(path.c_str());
    wisdom_loaded() = true;
  }

  // Export wisdom to file (called at shutdown)
  void export_wisdom() {
    if (!wisdom_loaded()) return;

    std::string path = get_wisdom_path();
    // Export accumulated wisdom for future runs
    fftwf_export_wisdom_to_filename(path.c_str());
  }

#ifdef ADAPT_HAVE_FFTW_THREADS
  // One-time initialization to enable thread-safe execution (not planning)
  // Requires linking with fftw3f_threads
  struct FFTWThreadInit {
    FFTWThreadInit() {
      fftwf_init_threads();
      import_wisdom();  // Load wisdom on startup
    }
    ~FFTWThreadInit() {
      export_wisdom();  // Save wisdom on shutdown
      fftwf_cleanup_threads();
    }
  };

  void ensure_fftw_threads() {
    static FFTWThreadInit init;
    (void)init;
  }
#else
  // No FFTW threads library available - mutex protection alone is sufficient
  // for thread-safe planning, but concurrent FFT execution on different data
  // is still safe with the same plan.
  struct FFTWInit {
    FFTWInit() {
      import_wisdom();  // Load wisdom on startup
    }
    ~FFTWInit() {
      export_wisdom();  // Save wisdom on shutdown
    }
  };

  void ensure_fftw_threads() {
    static FFTWInit init;
    (void)init;
  }
#endif
}

FFTWPlanC::FFTWPlanC(std::size_t nfft) : nfft_(nfft) {
  if (nfft_ == 0) throw std::runtime_error("nfft must be > 0");

  ensure_fftw_threads();

  std::lock_guard<std::mutex> lock(get_fftw_mutex());

  fftwf_complex* buf = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * nfft_);
  if (!buf) throw std::runtime_error("fftwf_malloc failed");

  // Try WISDOM_ONLY first (instant if wisdom exists for this size)
  plan_fwd_ = fftwf_plan_dft_1d((int)nfft_, buf, buf, FFTW_FORWARD, FFTW_WISDOM_ONLY);
  plan_inv_ = fftwf_plan_dft_1d((int)nfft_, buf, buf, FFTW_BACKWARD, FFTW_WISDOM_ONLY);

  // If wisdom doesn't exist, use PATIENT for better long-term performance
  // (wisdom is persisted, so this cost is amortized over all future runs)
  if (!plan_fwd_) {
    plan_fwd_ = fftwf_plan_dft_1d((int)nfft_, buf, buf, FFTW_FORWARD, FFTW_PATIENT);
  }
  if (!plan_inv_) {
    plan_inv_ = fftwf_plan_dft_1d((int)nfft_, buf, buf, FFTW_BACKWARD, FFTW_PATIENT);
  }

  fftwf_free(buf);

  if (!plan_fwd_ || !plan_inv_) {
    if (plan_fwd_) fftwf_destroy_plan((fftwf_plan)plan_fwd_);
    if (plan_inv_) fftwf_destroy_plan((fftwf_plan)plan_inv_);
    plan_fwd_ = plan_inv_ = nullptr;
    throw std::runtime_error("FFTW plan creation failed");
  }
}

FFTWPlanC::~FFTWPlanC() {
  if (plan_fwd_ || plan_inv_) {
    std::lock_guard<std::mutex> lock(get_fftw_mutex());
    if (plan_fwd_) fftwf_destroy_plan((fftwf_plan)plan_fwd_);
    if (plan_inv_) fftwf_destroy_plan((fftwf_plan)plan_inv_);
  }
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
