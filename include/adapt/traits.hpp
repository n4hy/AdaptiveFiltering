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

// Extract the scalar type from T (T itself if real, or the underlying type if complex)
template <typename T>
struct scalar_type { using type = T; };

template <typename T>
struct scalar_type<std::complex<T>> { using type = T; };

template <typename T>
using scalar_type_t = typename scalar_type<T>::type;

template <typename T>
inline T conj_if_needed(const T& v) {
  if constexpr (is_complex_v<T>) return std::conj(v);
  else return v;
}

// Returns |v|^2 with appropriate precision (preserves float/double)
template <typename T>
inline auto abs2(const T& v) -> scalar_type_t<T> {
  if constexpr (is_complex_v<T>) {
    return std::norm(v);
  } else {
    return v * v;
  }
}

} // namespace adapt
