cmake_minimum_required(VERSION 3.16)
project(adapt_filters LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(ADAPT_FILTERS_BUILD_TESTS "Build unit tests" ON)
option(ADAPT_FILTERS_BUILD_EXAMPLES "Build examples" ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(FFTW3F REQUIRED IMPORTED_TARGET fftw3f)

add_library(adapt_filters
  src/fftw_wrap.cpp
  src/adaptive_fir.cpp
)

target_include_directories(adapt_filters
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(adapt_filters
  PUBLIC PkgConfig::FFTW3F
)

target_compile_options(adapt_filters PRIVATE -Wall -Wextra -Wpedantic)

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
endif()

if(ADAPT_FILTERS_BUILD_EXAMPLES)
  add_executable(example_system_identification examples/example_system_identification.cpp)
  target_link_libraries(example_system_identification PRIVATE adapt_filters)

  add_executable(example_noise_canceller examples/example_noise_canceller.cpp)
  target_link_libraries(example_noise_canceller PRIVATE adapt_filters)
endif()

add_executable(test_block_nlms_complex_converges tests/test_block_nlms_complex_converges.cpp)
target_link_libraries(test_block_nlms_complex_converges PRIVATE adapt_filters)
add_test(NAME test_block_nlms_complex_converges COMMAND test_block_nlms_complex_converges)
