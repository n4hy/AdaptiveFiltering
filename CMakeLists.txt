cmake_minimum_required(VERSION 3.18)
project(adapt_filters LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# =============================================================================
# Build Options
# =============================================================================
option(ADAPT_FILTERS_BUILD_TESTS "Build unit tests" ON)
option(ADAPT_FILTERS_BUILD_EXAMPLES "Build examples" ON)
option(ADAPT_FILTERS_BUILD_BENCHMARKS "Build benchmarks" OFF)

# SIMD Options
option(ADAPT_USE_AVX2 "Enable AVX2 optimizations (x86_64)" ON)
option(ADAPT_USE_AVX512 "Enable AVX-512 optimizations (x86_64)" OFF)
option(ADAPT_USE_NEON "Enable ARM NEON optimizations" ON)

# Platform-specific Options
option(ADAPT_TARGET_PI5 "Optimize specifically for Raspberry Pi 5 (Cortex-A76)" OFF)
option(ADAPT_TARGET_PI4 "Optimize specifically for Raspberry Pi 4 (Cortex-A72)" OFF)

# CUDA Options
option(ADAPT_USE_CUDA "Enable NVIDIA CUDA acceleration" OFF)
set(ADAPT_CUDA_ARCH "75" CACHE STRING "CUDA architecture (e.g., 75 for Turing, 86 for Ampere)")

# OptMathKernels Integration
option(ADAPT_USE_OPTMATH "Enable OptMathKernels integration for enhanced SIMD/GPU support" OFF)
set(ADAPT_OPTMATH_PATH "" CACHE PATH "Path to OptMathKernels installation (leave empty for system default)")

# =============================================================================
# Platform and Architecture Detection
# =============================================================================
include(CheckCXXSourceCompiles)
include(CheckCXXCompilerFlag)

set(ADAPT_ARCH_X86_64 OFF)
set(ADAPT_ARCH_ARM64 OFF)
set(ADAPT_ARCH_ARM32 OFF)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
  set(ADAPT_ARCH_X86_64 ON)
  message(STATUS "Detected architecture: x86_64")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
  set(ADAPT_ARCH_ARM64 ON)
  message(STATUS "Detected architecture: ARM64 (AArch64)")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm|ARM")
  set(ADAPT_ARCH_ARM32 ON)
  message(STATUS "Detected architecture: ARM32")
else()
  message(STATUS "Detected architecture: ${CMAKE_SYSTEM_PROCESSOR} (generic)")
endif()

# =============================================================================
# SIMD Feature Detection
# =============================================================================
set(ADAPT_SIMD_FLAGS "")
set(ADAPT_HAS_AVX2 OFF)
set(ADAPT_HAS_AVX512 OFF)
set(ADAPT_HAS_NEON OFF)

if(ADAPT_ARCH_X86_64)
  # Check for AVX2 + FMA support
  if(ADAPT_USE_AVX2)
    check_cxx_compiler_flag("-mavx2 -mfma" COMPILER_SUPPORTS_AVX2)
    if(COMPILER_SUPPORTS_AVX2)
      set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma")
      check_cxx_source_compiles("
        #include <immintrin.h>
        int main() {
          __m256 a = _mm256_setzero_ps();
          __m256 b = _mm256_setzero_ps();
          __m256 c = _mm256_fmadd_ps(a, b, a);
          (void)c;
          return 0;
        }
      " HAVE_AVX2_FMA)
      unset(CMAKE_REQUIRED_FLAGS)

      if(HAVE_AVX2_FMA)
        set(ADAPT_HAS_AVX2 ON)
        list(APPEND ADAPT_SIMD_FLAGS -mavx2 -mfma)
        message(STATUS "AVX2 + FMA: ENABLED")
      endif()
    endif()
  endif()

  # Check for AVX-512 support
  if(ADAPT_USE_AVX512)
    check_cxx_compiler_flag("-mavx512f -mavx512dq" COMPILER_SUPPORTS_AVX512)
    if(COMPILER_SUPPORTS_AVX512)
      set(CMAKE_REQUIRED_FLAGS "-mavx512f -mavx512dq")
      check_cxx_source_compiles("
        #include <immintrin.h>
        int main() {
          __m512 a = _mm512_setzero_ps();
          (void)a;
          return 0;
        }
      " HAVE_AVX512)
      unset(CMAKE_REQUIRED_FLAGS)

      if(HAVE_AVX512)
        set(ADAPT_HAS_AVX512 ON)
        list(APPEND ADAPT_SIMD_FLAGS -mavx512f -mavx512dq)
        message(STATUS "AVX-512: ENABLED")
      endif()
    endif()
  endif()
endif()

if(ADAPT_ARCH_ARM64 OR ADAPT_ARCH_ARM32)
  if(ADAPT_USE_NEON)
    # NEON is always available on AArch64
    if(ADAPT_ARCH_ARM64)
      set(ADAPT_HAS_NEON ON)
      message(STATUS "ARM NEON: ENABLED (AArch64 native)")

      # Platform-specific tuning
      if(ADAPT_TARGET_PI5)
        list(APPEND ADAPT_SIMD_FLAGS -mcpu=cortex-a76 -mtune=cortex-a76)
        message(STATUS "Target: Raspberry Pi 5 (Cortex-A76)")
      elseif(ADAPT_TARGET_PI4)
        list(APPEND ADAPT_SIMD_FLAGS -mcpu=cortex-a72 -mtune=cortex-a72)
        message(STATUS "Target: Raspberry Pi 4 (Cortex-A72)")
      else()
        # Generic ARMv8-A with SIMD
        list(APPEND ADAPT_SIMD_FLAGS -march=armv8-a+simd)
      endif()
    else()
      # ARM32 with NEON
      check_cxx_compiler_flag("-mfpu=neon" COMPILER_SUPPORTS_NEON)
      if(COMPILER_SUPPORTS_NEON)
        set(ADAPT_HAS_NEON ON)
        list(APPEND ADAPT_SIMD_FLAGS -mfpu=neon -mfloat-abi=hard)
        message(STATUS "ARM NEON: ENABLED (ARM32)")
      endif()
    endif()
  endif()
endif()

# =============================================================================
# FFTW3 Dependency
# =============================================================================
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFTW3F REQUIRED IMPORTED_TARGET fftw3f)

# Check for FFTW threads support (needed for thread safety fix)
pkg_check_modules(FFTW3F_THREADS IMPORTED_TARGET fftw3f_threads)
if(FFTW3F_THREADS_FOUND)
  message(STATUS "FFTW3 threads: FOUND")
  set(ADAPT_HAS_FFTW_THREADS ON)
else()
  message(STATUS "FFTW3 threads: NOT FOUND (thread-safe init disabled)")
  set(ADAPT_HAS_FFTW_THREADS OFF)
endif()

# =============================================================================
# OptMathKernels Integration
# =============================================================================
if(ADAPT_USE_OPTMATH)
  if(ADAPT_OPTMATH_PATH)
    # Use specified path
    set(OptMathKernels_DIR "${ADAPT_OPTMATH_PATH}/lib/cmake/OptMathKernels")
    find_package(OptMathKernels REQUIRED HINTS ${ADAPT_OPTMATH_PATH})
  else()
    # Try system path or local user install
    find_package(OptMathKernels QUIET)
    if(NOT OptMathKernels_FOUND)
      # Try common local installation paths
      find_package(OptMathKernels QUIET
        HINTS
          "$ENV{HOME}/OptimizedKernelsForRaspberryPi5_NvidiaCUDA/build"
          "/usr/local/lib/cmake/OptMathKernels"
      )
    endif()
  endif()

  if(OptMathKernels_FOUND)
    message(STATUS "OptMathKernels: FOUND")
    set(ADAPT_HAS_OPTMATH ON)
  else()
    message(WARNING "OptMathKernels requested but not found. Integration disabled.")
    message(STATUS "  Set ADAPT_OPTMATH_PATH to the OptMathKernels install directory")
    message(STATUS "  or install OptMathKernels system-wide")
    set(ADAPT_HAS_OPTMATH OFF)
  endif()
else()
  set(ADAPT_HAS_OPTMATH OFF)
endif()

# =============================================================================
# CUDA Support
# =============================================================================
if(ADAPT_USE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)

  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_ARCHITECTURES ${ADAPT_CUDA_ARCH})

    message(STATUS "CUDA: ENABLED (arch ${ADAPT_CUDA_ARCH})")
    set(ADAPT_HAS_CUDA ON)
  else()
    message(WARNING "CUDA requested but no CUDA compiler found")
    set(ADAPT_HAS_CUDA OFF)
  endif()
else()
  set(ADAPT_HAS_CUDA OFF)
endif()

# =============================================================================
# Main Library
# =============================================================================
set(ADAPT_SOURCES
  src/fftw_wrap.cpp
  src/adaptive_fir.cpp
)

if(ADAPT_HAS_CUDA)
  list(APPEND ADAPT_SOURCES
    src/cuda/fft_cuda.cu
    src/cuda/kernels_cuda.cu
  )
endif()

add_library(adapt_filters ${ADAPT_SOURCES})

target_include_directories(adapt_filters
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(adapt_filters
  PUBLIC PkgConfig::FFTW3F
)

# Link FFTW threads if available
if(ADAPT_HAS_FFTW_THREADS)
  target_link_libraries(adapt_filters PUBLIC PkgConfig::FFTW3F_THREADS)
  target_compile_definitions(adapt_filters PRIVATE ADAPT_HAVE_FFTW_THREADS=1)
endif()

# Link CUDA libraries if enabled
if(ADAPT_HAS_CUDA)
  target_link_libraries(adapt_filters
    PUBLIC
      CUDA::cufft
      CUDA::cublas
      CUDA::cudart
  )
  target_compile_definitions(adapt_filters PUBLIC ADAPT_HAVE_CUDA=1)
endif()

# Link OptMathKernels if enabled
if(ADAPT_HAS_OPTMATH)
  target_link_libraries(adapt_filters
    PUBLIC
      OptMathKernels::OptMathKernels
  )
  target_compile_definitions(adapt_filters PUBLIC ADAPT_USE_OPTMATH=1)
  # Also enable OptMath's CUDA if both are available
  if(ADAPT_HAS_CUDA)
    target_compile_definitions(adapt_filters PUBLIC OPTMATH_USE_CUDA=1)
  endif()
endif()

# Compile options
target_compile_options(adapt_filters PRIVATE
  -Wall -Wextra -Wpedantic
  ${ADAPT_SIMD_FLAGS}
)

# Propagate SIMD flags to dependents for header-only kernel usage
target_compile_options(adapt_filters PUBLIC ${ADAPT_SIMD_FLAGS})

# =============================================================================
# Configuration Header
# =============================================================================
configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/adapt_config.hpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/include/adapt/adapt_config.hpp
  @ONLY
)

target_include_directories(adapt_filters
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
)

# =============================================================================
# Tests
# =============================================================================
enable_testing()

if(ADAPT_FILTERS_BUILD_TESTS)
  add_executable(test_lms_system_id tests/test_lms_system_id.cpp)
  target_link_libraries(test_lms_system_id PRIVATE adapt_filters)
  add_test(NAME test_lms_system_id COMMAND test_lms_system_id)

  add_executable(test_nlms_scale_invariance tests/test_nlms_scale_invariance.cpp)
  target_link_libraries(test_nlms_scale_invariance PRIVATE adapt_filters)
  add_test(NAME test_nlms_scale_invariance COMMAND test_nlms_scale_invariance)

  add_executable(test_block_fft_matches_direct tests/test_block_fft_matches_direct.cpp)
  target_link_libraries(test_block_fft_matches_direct PRIVATE adapt_filters)
  add_test(NAME test_block_fft_matches_direct COMMAND test_block_fft_matches_direct)

  add_executable(test_block_nlms_complex_converges tests/test_block_nlms_complex_converges.cpp)
  target_link_libraries(test_block_nlms_complex_converges PRIVATE adapt_filters)
  add_test(NAME test_block_nlms_complex_converges COMMAND test_block_nlms_complex_converges)

  # SIMD kernel tests
  add_executable(test_simd_kernels tests/test_simd_kernels.cpp)
  target_link_libraries(test_simd_kernels PRIVATE adapt_filters)
  add_test(NAME test_simd_kernels COMMAND test_simd_kernels)
endif()

# =============================================================================
# Examples
# =============================================================================
if(ADAPT_FILTERS_BUILD_EXAMPLES)
  add_executable(example_system_identification examples/example_system_identification.cpp)
  target_link_libraries(example_system_identification PRIVATE adapt_filters)

  add_executable(example_noise_canceller examples/example_noise_canceller.cpp)
  target_link_libraries(example_noise_canceller PRIVATE adapt_filters)
endif()

# =============================================================================
# Benchmarks
# =============================================================================
if(ADAPT_FILTERS_BUILD_BENCHMARKS)
  add_executable(benchmark_kernels benchmarks/benchmark_kernels.cpp)
  target_link_libraries(benchmark_kernels PRIVATE adapt_filters)
  target_compile_options(benchmark_kernels PRIVATE -O3)
endif()

# =============================================================================
# Installation
# =============================================================================
include(GNUInstallDirs)

install(TARGETS adapt_filters
  EXPORT adapt_filters-targets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY include/adapt
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/include/adapt
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

# =============================================================================
# Summary
# =============================================================================
message(STATUS "")
message(STATUS "=== Adapt Filters Build Configuration ===")
message(STATUS "  Architecture:    ${CMAKE_SYSTEM_PROCESSOR}")
message(STATUS "  C++ Standard:    C++${CMAKE_CXX_STANDARD}")
message(STATUS "  Build Type:      ${CMAKE_BUILD_TYPE}")
message(STATUS "")
message(STATUS "  SIMD Support:")
message(STATUS "    AVX2 + FMA:    ${ADAPT_HAS_AVX2}")
message(STATUS "    AVX-512:       ${ADAPT_HAS_AVX512}")
message(STATUS "    ARM NEON:      ${ADAPT_HAS_NEON}")
message(STATUS "")
message(STATUS "  Acceleration:")
message(STATUS "    CUDA:          ${ADAPT_HAS_CUDA}")
message(STATUS "    FFTW Threads:  ${ADAPT_HAS_FFTW_THREADS}")
message(STATUS "    OptMathKernels: ${ADAPT_HAS_OPTMATH}")
message(STATUS "")
message(STATUS "  Build Options:")
message(STATUS "    Tests:         ${ADAPT_FILTERS_BUILD_TESTS}")
message(STATUS "    Examples:      ${ADAPT_FILTERS_BUILD_EXAMPLES}")
message(STATUS "    Benchmarks:    ${ADAPT_FILTERS_BUILD_BENCHMARKS}")
message(STATUS "==========================================")
message(STATUS "")
