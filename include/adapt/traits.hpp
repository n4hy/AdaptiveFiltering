#pragma once
#include <complex>
#include <type_traits>

namespace adapt {

template <typename T>
struct is_complex : std::false_type {};

template <typename T>
struct is_complex<std::complex<T>> : std::true_type {};

template <typename T>
inline constexpr bool is_complex_v = is_complex<T>::value;

template <typename T>
inline T conj_if_needed(const T& v) {
  if constexpr (is_complex_v<T>) return std::conj(v);
  else return v;
}

template <typename T>
inline float abs2(const T& v) {
  if constexpr (is_complex_v<T>) {
    return static_cast<float>(std::norm(v));
  } else {
    return static_cast<float>(v * v);
  }
}

} // namespace adapt
