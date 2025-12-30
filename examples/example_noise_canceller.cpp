#include "adapt/adaptive_fir.hpp"
#include <complex>
#include <cstdio>
#include <random>
#include <vector>

using cplx = std::complex<float>;

int main() {
  const std::size_t M = 48;
  const std::size_t N = 20000;

  std::mt19937 rng(9);
  std::normal_distribution<float> g(0.0f, 1.0f);

  std::vector<cplx> s(N), v2(N), v1(N), primary(N), d(N), y(N);

  for (size_t n=0;n<N;++n) {
    s[n]  = cplx(0.2f*g(rng), 0.2f*g(rng));
    v2[n] = cplx(g(rng), g(rng));
  }

  std::vector<cplx> h(M, cplx(0,0));
  h[0]=cplx(0.7f,0.1f); h[3]=cplx(-0.3f,0.05f); h[10]=cplx(0.1f,0.0f);

  for (size_t n=0;n<N;++n){
    cplx acc=0.0f;
    for (size_t k=0;k<M;++k) if(n>=k) acc += std::conj(h[k])*v2[n-k];
    v1[n]=acc;
    primary[n]=s[n] + v1[n];
    d[n]=primary[n];
  }

  adapt::Params p; p.mu=0.2f; p.eps=1e-3f;
  adapt::AdaptiveFIR<cplx> af(M, adapt::Algorithm::NLMS, p);

  af.process(adapt::Span<const cplx>(v2.data(), v2.size()),
             adapt::Span<const cplx>(d.data(), d.size()),
             adapt::Span<cplx>(y.data(), y.size()));

  std::printf("First 5 cleaned samples (d - y):\n");
  for (size_t i=0;i<5;++i) {
    cplx e = d[i] - y[i];
    std::printf("%zu: (%.4f, %.4f)\n", i, e.real(), e.imag());
  }
  return 0;
}
