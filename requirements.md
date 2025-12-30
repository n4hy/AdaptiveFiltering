# Requirements (Linux)

- g++ or clang++ with C++20 support
- CMake >= 3.16
- pkg-config
- FFTW3 (single-precision) development package

## Ubuntu/Debian

```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config libfftw3-dev
```

Notes:
- This repo uses FFTW's single-precision API (fftwf_*).
- FFT sizes are selected to have small prime factors (2,3,5,7).
