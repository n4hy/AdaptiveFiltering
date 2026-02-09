// Test Span utility class
#include "adapt/span.hpp"
#include <cstdio>
#include <vector>

#define REQUIRE(cond) do { if(!(cond)) { \
  std::fprintf(stderr, "REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); return 1; } } while(0)

int main() {
  std::printf("Testing Span...\n");

  // Test 1: Default constructor
  std::printf("  default constructor: ");
  {
    adapt::Span<float> s;
    REQUIRE(s.data() == nullptr);
    REQUIRE(s.size() == 0);
    REQUIRE(s.empty());
  }
  std::printf("PASS\n");

  // Test 2: Pointer+size constructor
  std::printf("  pointer+size constructor: ");
  {
    float arr[] = {1.0f, 2.0f, 3.0f};
    adapt::Span<float> s(arr, 3);
    REQUIRE(s.data() == arr);
    REQUIRE(s.size() == 3);
    REQUIRE(!s.empty());
  }
  std::printf("PASS\n");

  // Test 3: Element access
  std::printf("  element access: ");
  {
    float arr[] = {10.0f, 20.0f, 30.0f, 40.0f};
    adapt::Span<float> s(arr, 4);
    REQUIRE(s[0] == 10.0f);
    REQUIRE(s[1] == 20.0f);
    REQUIRE(s[2] == 30.0f);
    REQUIRE(s[3] == 40.0f);
  }
  std::printf("PASS\n");

  // Test 4: Const span
  std::printf("  const span: ");
  {
    const float arr[] = {1.0f, 2.0f, 3.0f};
    adapt::Span<const float> s(arr, 3);
    REQUIRE(s[0] == 1.0f);
    REQUIRE(s.size() == 3);
  }
  std::printf("PASS\n");

  // Test 5: Span from vector
  std::printf("  span from vector: ");
  {
    std::vector<float> v = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    adapt::Span<float> s(v.data(), v.size());
    REQUIRE(s.size() == 5);
    s[2] = 99.0f;
    REQUIRE(v[2] == 99.0f);  // Modification through span
  }
  std::printf("PASS\n");

  // Test 6: Zero-size span with valid pointer
  std::printf("  zero-size span: ");
  {
    float x = 1.0f;
    adapt::Span<float> s(&x, 0);
    REQUIRE(s.empty());
    REQUIRE(s.size() == 0);
  }
  std::printf("PASS\n");

  std::printf("All Span tests passed!\n");
  return 0;
}
