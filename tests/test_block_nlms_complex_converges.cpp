#include "adapt/adaptive_fir.hpp"
#include <complex>
#include <cstdio>
#include <random>
#include <vector>
#include <cmath>

#define REQUIRE(cond) do { if(!(cond)) {   std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); return 1; } } while(0)

using cplx = std::complex<float>;

static float weight_nmse(const std::vector<cplx>& w, const std::vector<cplx>& h) {
  float err=0.0f, ref=0.0f;
  for (size_t i=0;i<w.size();++i){
    cplx e = w[i] - h[i];
    err += std::norm(e);
    ref += std::norm(h[i]);
  }
  return err/(ref + 1e-12f);
}

int main() {
  const std::size_t M = 96;
  const std::size_t N = 60000;

  std::mt19937 rng(77);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::normal_distribution<float> n(0.0f, 0.01f);

  std::vector<cplx> h(M, cplx(0,0));
  h[0]  = cplx(0.55f,  0.15f);
  h[7]  = cplx(-0.20f, 0.05f);
  h[19] = cplx(0.12f, -0.03f);
  h[55] = cplx(0.05f,  0.02f);

  std::vector<cplx> x(N), d(N);
  for (size_t i=0;i<N;++i) x[i] = cplx(g(rng), g(rng));

  for (size_t nn=0; nn<N; ++nn) {
    cplx acc = 0.0f;
    for (size_t k=0;k<M;++k) if (nn >= k) acc += std::conj(h[k]) * x[nn-k];
    d[nn] = acc + cplx(n(rng), n(rng));
  }

  adapt::Params p;
  p.mu  = 0.4f;
  p.eps = 1e-3f;

  adapt::AdaptiveFIR<cplx> af(M, adapt::Algorithm::BLOCK_NLMS, p);
  af.process(adapt::Span<const cplx>((cplx*)x.data(), x.size()),
             adapt::Span<const cplx>((cplx*)d.data(), d.size()));

  float nmse = weight_nmse(af.weights(), h);
  REQUIRE(nmse < 0.3f);
  return 0;
}
