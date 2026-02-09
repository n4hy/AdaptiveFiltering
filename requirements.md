# Requirements (Linux)

## Required

- g++ or clang++ with **C++20** support (GCC 10+, Clang 12+)
- CMake >= **3.18**
- pkg-config
- FFTW3 single-precision development package (`libfftw3-dev`)

## Optional

- FFTW3 threads library (for thread-safe FFTW initialization)
- NVIDIA CUDA Toolkit 11.0+ (for GPU acceleration)
- [OptMathKernels](https://github.com/user/OptimizedKernelsForRaspberryPi5_NvidiaCUDA) (for enhanced ARM NEON performance)

## Ubuntu/Debian

```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config libfftw3-dev
```

## Notes

- This repo uses FFTW's single-precision API (`fftwf_*`).
- FFT sizes are selected to have small prime factors (2, 3, 5, 7) for optimal FFTW performance.
- FFTW wisdom is cached to `~/.adapt_fftw_wisdom` for faster subsequent plan creation.
- On ARM64 (Raspberry Pi 4/5), NEON SIMD is always available and enabled by default.
- OptMathKernels provides further-optimized NEON kernels for dot product, complex multiply, and fused multiply-add operations.
