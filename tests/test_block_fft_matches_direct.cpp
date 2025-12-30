#include "adapt/adaptive_fir.hpp"
#include <complex>
#include <cstdio>
#include <random>
#include <vector>
#include <cmath>

#define REQUIRE(cond) do { if(!(cond)) { \
  std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); return 1; } } while(0)

using cplx = std::complex<float>;

static float rms_err(const std::vector<cplx>& a, const std::vector<cplx>& b) {
  float acc=0.0f;
  for (size_t i=0;i<a.size();++i){
    cplx e=a[i]-b[i];
    acc += std::norm(e);
  }
  return std::sqrt(acc/(float)a.size());
}

int main() {
  const std::size_t M = 64; // triggers FFT path
  const std::size_t N = 4096;

  std::mt19937 rng(7);
  std::normal_distribution<float> gauss(0.0f, 1.0f);

  std::vector<cplx> w(M, cplx(0.0f,0.0f));
  w[0]=cplx(0.5f, -0.1f);
  w[5]=cplx(-0.2f, 0.05f);
  w[20]=cplx(0.1f, 0.0f);

  std::vector<cplx> x(N), d(N), yfft(N), ydir(N);
  for (size_t n=0;n<N;++n) x[n]=cplx(gauss(rng), gauss(rng));

  for (size_t n=0;n<N;++n){
    cplx acc=0.0f;
    for (size_t k=0;k<M;++k) if(n>=k) acc += std::conj(w[k]) * x[n-k];
    ydir[n]=acc;
    d[n]=acc;
  }

  adapt::Params p; p.mu=0.0f; p.eps=1e-6f;
  adapt::AdaptiveFIR<cplx> af(M, adapt::Algorithm::BLOCK_LMS, p);
  af.set_weights(w);

  af.process(adapt::Span<const cplx>(x.data(), x.size()),
             adapt::Span<const cplx>(d.data(), d.size()),
             adapt::Span<cplx>(yfft.data(), yfft.size()));

  float e = rms_err(yfft, ydir);
  REQUIRE(e < 1e-2f);

  return 0;
}
