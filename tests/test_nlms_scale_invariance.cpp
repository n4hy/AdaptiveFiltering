#include "adapt/adaptive_fir.hpp"
#include <cstdio>
#include <random>
#include <vector>

#define REQUIRE(cond) do { if(!(cond)) { \
  std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); return 1; } } while(0)

static float weight_nmse(const std::vector<float>& w, const std::vector<float>& h) {
  float err=0.0f, ref=0.0f;
  for (size_t i=0;i<w.size();++i){ float e=w[i]-h[i]; err+=e*e; ref+=h[i]*h[i]; }
  return err/(ref+1e-9f);
}

int main() {
  const std::size_t M = 32;
  std::vector<float> h(M, 0.0f);
  h[0]=0.7f; h[5]=-0.25f; h[10]=0.1f;

  const std::size_t N = 15000;
  std::mt19937 rng(42);
  std::normal_distribution<float> gauss(0.0f, 1.0f);

  std::vector<float> x(N), d(N);
  for (size_t n=0;n<N;++n) x[n]=gauss(rng);

  for (size_t n=0;n<N;++n){
    float acc=0.0f;
    for(size_t k=0;k<M;++k) if(n>=k) acc+=h[k]*x[n-k];
    d[n]=acc;
  }

  auto run = [&](float scale)->float {
    std::vector<float> xs=x, ds=d;
    for (auto& v: xs) v*=scale;
    for (auto& v: ds) v*=scale;

    adapt::Params p; p.mu=0.5f; p.eps=1e-3f;
    adapt::AdaptiveFIR<float> af(M, adapt::Algorithm::NLMS, p);
    af.process(adapt::Span<const float>(xs.data(), xs.size()),
               adapt::Span<const float>(ds.data(), ds.size()));
    return weight_nmse(af.weights(), h);
  };

  float nmse1 = run(1.0f);
  float nmse100 = run(100.0f);

  REQUIRE(nmse1 < 0.2f);
  REQUIRE(nmse100 < 0.2f);

  return 0;
}
