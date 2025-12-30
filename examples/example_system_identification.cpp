#include "adapt/adaptive_fir.hpp"
#include <cstdio>
#include <random>
#include <vector>

int main() {
  const std::size_t M = 96; // triggers FFT for block algorithms
  const std::size_t N = 48000;

  std::vector<float> h(M, 0.0f);
  h[0]=0.6f; h[10]=-0.2f; h[25]=0.1f; h[60]=0.05f;

  std::mt19937 rng(1);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  std::normal_distribution<float> noise(0.0f, 0.01f);

  std::vector<float> x(N), d(N), y(N);
  for (size_t n=0;n<N;++n) x[n]=gauss(rng);

  for (size_t n=0;n<N;++n) {
    float acc=0.0f;
    for (size_t k=0;k<M;++k) if(n>=k) acc += h[k]*x[n-k];
    d[n]=acc + noise(rng);
  }

  adapt::Params p;
  p.mu = 0.5f;
  p.eps = 1e-3f;

  adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::BLOCK_NLMS, p);
  af.process(adapt::Span<const float>(x.data(), x.size()),
             adapt::Span<const float>(d.data(), d.size()),
             adapt::Span<float>(y.data(), y.size()));

  const auto& w = af.weights();
  std::printf("First 12 learned taps:\n");
  for (size_t i=0;i<12 && i<w.size();++i) {
    std::printf("w[%zu]=%.6f\n", i, w[i]);
  }
  return 0;
}
