#pragma once

// SIMD feature detection and configuration for adaptive filter kernels

namespace adapt {
namespace kernels {

// Compile-time SIMD feature flags
// These are set by CMake based on detected CPU features

#if defined(__AVX2__) && defined(__FMA__)
  #define ADAPT_HAVE_AVX2 1
#else
  #define ADAPT_HAVE_AVX2 0
#endif

#if defined(__AVX512F__) && defined(__AVX512DQ__)
  #define ADAPT_HAVE_AVX512 1
#else
  #define ADAPT_HAVE_AVX512 0
#endif

// Additional AVX-512 variants (for future use)
#if defined(__AVX512VL__)
  #define ADAPT_HAVE_AVX512VL 1
#else
  #define ADAPT_HAVE_AVX512VL 0
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
  #define ADAPT_HAVE_NEON 1
#else
  #define ADAPT_HAVE_NEON 0
#endif

// Runtime feature detection (for dispatcher)
struct CPUFeatures {
  bool avx2 = false;
  bool avx512 = false;
  bool fma = false;
  bool neon = false;

  static CPUFeatures detect();
};

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  #include <cpuid.h>
  inline CPUFeatures CPUFeatures::detect() {
    CPUFeatures f;
    unsigned int eax, ebx, ecx, edx;

    // Check for AVX2 and FMA (function 7, subfunction 0)
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
      f.avx2 = (ebx & (1 << 5)) != 0;  // AVX2
    }

    // Check for FMA (function 1)
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
      f.fma = (ecx & (1 << 12)) != 0;  // FMA
    }

    // Check for AVX-512F and AVX-512DQ (function 7, subfunction 0)
    // Both are required for our AVX-512 kernels
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
      bool avx512f = (ebx & (1 << 16)) != 0;   // AVX-512F
      bool avx512dq = (ebx & (1 << 17)) != 0;  // AVX-512DQ
      f.avx512 = avx512f && avx512dq;
    }

    return f;
  }
#elif defined(__aarch64__) || defined(__ARM_NEON)
  inline CPUFeatures CPUFeatures::detect() {
    CPUFeatures f;
    f.neon = true;  // Always available on AArch64
    return f;
  }
#else
  inline CPUFeatures CPUFeatures::detect() {
    return CPUFeatures{};
  }
#endif

// Get cached CPU features (singleton)
inline const CPUFeatures& cpu_features() {
  static const CPUFeatures features = CPUFeatures::detect();
  return features;
}

} // namespace kernels
} // namespace adapt
