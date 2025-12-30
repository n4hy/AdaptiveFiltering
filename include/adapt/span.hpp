#pragma once
#include <cstddef>

namespace adapt {

// Minimal span for pointer+length semantics (GNU Radio-friendly).
template <typename T>
class Span {
public:
  using element_type = T;
  using pointer = T*;

  constexpr Span() : p_(nullptr), n_(0) {}
  constexpr Span(pointer p, std::size_t n) : p_(p), n_(n) {}

  constexpr pointer data() const { return p_; }
  constexpr std::size_t size() const { return n_; }
  constexpr bool empty() const { return n_ == 0; }

  constexpr T& operator[](std::size_t i) const { return p_[i]; }

private:
  pointer p_;
  std::size_t n_;
};

} // namespace adapt
