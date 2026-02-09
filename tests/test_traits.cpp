// Test type traits utilities
#include "adapt/traits.hpp"
#include <cstdio>
#include <cmath>
#include <complex>

#define REQUIRE(cond) do { if(!(cond)) { \
  std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); return 1; } } while(0)

int main() {
  std::printf("Testing traits...\n");

  // Test 1: is_complex
  std::printf("  is_complex: ");
  {
    REQUIRE(!adapt::is_complex_v<float>);
    REQUIRE(!adapt::is_complex_v<double>);
    REQUIRE(!adapt::is_complex_v<int>);
    REQUIRE(adapt::is_complex_v<std::complex<float>>);
    REQUIRE(adapt::is_complex_v<std::complex<double>>);
  }
  std::printf("PASS\n");

  // Test 2: scalar_type
  std::printf("  scalar_type: ");
  {
    static_assert(std::is_same_v<adapt::scalar_type_t<float>, float>);
    static_assert(std::is_same_v<adapt::scalar_type_t<double>, double>);
    static_assert(std::is_same_v<adapt::scalar_type_t<std::complex<float>>, float>);
    static_assert(std::is_same_v<adapt::scalar_type_t<std::complex<double>>, double>);
  }
  std::printf("PASS\n");

  // Test 3: conj_if_needed
  std::printf("  conj_if_needed: ");
  {
    // Real: should return same value
    REQUIRE(adapt::conj_if_needed(3.14f) == 3.14f);
    REQUIRE(adapt::conj_if_needed(-2.0f) == -2.0f);

    // Complex: should return conjugate
    std::complex<float> z(3.0f, 4.0f);
    auto cz = adapt::conj_if_needed(z);
    REQUIRE(cz.real() == 3.0f);
    REQUIRE(cz.imag() == -4.0f);
  }
  std::printf("PASS\n");

  // Test 4: abs2
  std::printf("  abs2: ");
  {
    // Real: should return v*v
    REQUIRE(adapt::abs2(3.0f) == 9.0f);
    REQUIRE(adapt::abs2(-2.0f) == 4.0f);
    REQUIRE(adapt::abs2(0.0f) == 0.0f);

    // Complex: should return |v|^2 = re^2 + im^2
    std::complex<float> z(3.0f, 4.0f);
    REQUIRE(adapt::abs2(z) == 25.0f);

    std::complex<float> z2(1.0f, 0.0f);
    REQUIRE(adapt::abs2(z2) == 1.0f);

    std::complex<float> z3(0.0f, 0.0f);
    REQUIRE(adapt::abs2(z3) == 0.0f);
  }
  std::printf("PASS\n");

  std::printf("All traits tests passed!\n");
  return 0;
}
