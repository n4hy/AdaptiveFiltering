# Adaptive FIR Filters (LMS, NLMS, Block LMS, Normalized Block LMS)

This repository implements **single-precision** adaptive FIR filters for **real** and **complex analytic** signals with **SIMD acceleration** (AVX2/NEON) and optional **CUDA GPU support**.

## Features

- **Algorithms:** LMS, NLMS, Block LMS, Normalized Block LMS
- **Signal Types:** Real (`float`) and complex (`std::complex<float>`)
- **FFT Acceleration:** Automatic overlap-save convolution for filters > 32 taps
- **SIMD Optimization:** AVX2+FMA (x86_64), ARM NEON (Raspberry Pi 4/5)
- **GPU Acceleration:** Optional NVIDIA CUDA support via cuFFT
- **Thread Safety:** Mutex-protected FFTW plan creation for multi-threaded use
- **GNU Radio Integration:** Ready-to-use `sync_block` wrappers

## Supported Platforms

| Platform | SIMD | GPU | Notes |
|----------|------|-----|-------|
| x86_64 Linux | AVX2+FMA | CUDA | Full optimization |
| Raspberry Pi 5 | NEON | - | Cortex-A76 tuned |
| Raspberry Pi 4 | NEON | - | Cortex-A72 tuned |
| Generic ARM64 | NEON | - | ARMv8-A baseline |

## Algorithms

- **LMS** - Least Mean Squares (sample-wise update)
- **NLMS** - Normalized LMS (scale-invariant adaptation)
- **Block LMS** - Block-based update (once per input block)
- **Normalized Block LMS** - Block NLMS with energy normalization

For block algorithms with **filter length > 32**, the implementation automatically uses an **FFT overlap-save** path backed by **FFTW3 single precision** (`fftw3f`). FFT sizes are chosen with small prime factors (2, 3, 5, 7) for optimal FFTW performance.

## Diagrams

### LMS / NLMS signal flow
![LMS Flow](docs/diagrams/lms_flow.svg)

### FFT overlap-save block adaptation
![FFT Overlap-Save](docs/diagrams/fft_overlap_save.svg)

## Complex Convention

Filtering uses the conjugate-weights convention:

$$y[n] = \sum_{k=0}^{M-1} \overline{w[k]} \cdot x[n-k]$$

Time-domain LMS/NLMS update:

$$w[k] \leftarrow w[k] + \mu \cdot \frac{\overline{e[n]} \cdot x[n-k]}{\|x\|^2 + \varepsilon}$$

The FFT block update is implemented to be **algebraically consistent** with these conventions (including conjugations).

## Installation

### Dependencies

**Required:**
- C++20 compiler (GCC 10+, Clang 12+)
- CMake 3.18+
- FFTW3 single-precision (`libfftw3-dev` or `fftw3f`)

**Optional:**
- FFTW3 threads (`libfftw3-dev` includes this on most systems)
- NVIDIA CUDA Toolkit 11.0+ (for GPU acceleration)

### Build (Linux - x86_64)

```bash
# Install dependencies
sudo apt update
sudo apt install -y build-essential cmake pkg-config libfftw3-dev

# Build with default options (AVX2 auto-detected)
mkdir -p build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

# Run tests
ctest --test-dir build
```

### Build (Raspberry Pi 5)

```bash
# Install dependencies
sudo apt update
sudo apt install -y build-essential cmake pkg-config libfftw3-dev

# Build with Pi5-specific optimizations
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DADAPT_TARGET_PI5=ON
cmake --build build -j4
ctest --test-dir build
```

### Build (Raspberry Pi 4)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DADAPT_TARGET_PI4=ON
cmake --build build -j4
```

### Build with CUDA (x86_64 + NVIDIA GPU)

```bash
# Install CUDA Toolkit first (https://developer.nvidia.com/cuda-downloads)

# Build with CUDA support
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DADAPT_USE_CUDA=ON \
      -DADAPT_CUDA_ARCH=86  # Adjust for your GPU (75=Turing, 86=Ampere, 89=Ada)
cmake --build build -j$(nproc)
```

## CMake Options

| Option | Default | Description |
|--------|---------|-------------|
| `ADAPT_FILTERS_BUILD_TESTS` | `ON` | Build unit tests |
| `ADAPT_FILTERS_BUILD_EXAMPLES` | `ON` | Build example programs |
| `ADAPT_FILTERS_BUILD_BENCHMARKS` | `OFF` | Build benchmark suite |
| `ADAPT_USE_AVX2` | `ON` | Enable AVX2 optimizations (x86_64) |
| `ADAPT_USE_AVX512` | `OFF` | Enable AVX-512 optimizations (x86_64) |
| `ADAPT_USE_NEON` | `ON` | Enable ARM NEON optimizations |
| `ADAPT_TARGET_PI5` | `OFF` | Optimize for Raspberry Pi 5 (Cortex-A76) |
| `ADAPT_TARGET_PI4` | `OFF` | Optimize for Raspberry Pi 4 (Cortex-A72) |
| `ADAPT_USE_CUDA` | `OFF` | Enable NVIDIA CUDA acceleration |
| `ADAPT_CUDA_ARCH` | `75` | CUDA compute capability |

## Usage

### Basic Example

```cpp
#include <adapt/adaptive_fir.hpp>
#include <vector>

int main() {
    // Create a 64-tap NLMS filter
    adapt::Params params;
    params.mu = 0.01f;   // Step size
    params.eps = 1e-6f;  // Regularization

    adapt::AdaptiveFIR<float> filter(64, adapt::Algorithm::NLMS, params);

    // Process signals
    std::vector<float> input(1024);    // Input signal
    std::vector<float> desired(1024);  // Desired/reference signal
    std::vector<float> output(1024);   // Filter output

    // ... fill input and desired ...

    filter.process(
        adapt::Span<const float>(input.data(), input.size()),
        adapt::Span<const float>(desired.data(), desired.size()),
        adapt::Span<float>(output.data(), output.size())
    );

    // Get adapted weights
    const auto& weights = filter.weights();

    return 0;
}
```

### Complex Signals

```cpp
#include <adapt/adaptive_fir.hpp>
#include <complex>

using cf32 = std::complex<float>;

adapt::AdaptiveFIR<cf32> filter(128, adapt::Algorithm::BLOCK_NLMS);

std::vector<cf32> x(4096), d(4096), y(4096);
// ... fill x and d ...

filter.process(
    adapt::Span<const cf32>(x.data(), x.size()),
    adapt::Span<const cf32>(d.data(), d.size()),
    adapt::Span<cf32>(y.data(), y.size())
);
```

### Runtime Parameter Updates

```cpp
// Parameters can be changed at runtime
filter.set_mu(0.005f);   // Reduce step size
filter.set_eps(1e-8f);   // Adjust regularization

// Reset filter state (keeps weights)
filter.reset_state();

// Set specific weights
std::vector<float> new_weights(64, 0.0f);
new_weights[0] = 1.0f;
filter.set_weights(new_weights);
```

### CUDA-Accelerated Filter

```cpp
#ifdef ADAPT_HAVE_CUDA
#include <adapt/cuda/adaptive_fir_cuda.hpp>

// GPU-accelerated filter (automatically falls back to CPU for small filters)
adapt::cuda::AdaptiveFIRCuda<float> gpu_filter(256, adapt::Algorithm::BLOCK_LMS);

// Check if GPU is being used
if (gpu_filter.is_using_gpu()) {
    std::cout << "Using GPU acceleration\n";
}

// Same API as CPU version
gpu_filter.process(x_span, d_span, y_span);
#endif
```

## API Reference

### `AdaptiveFIR<T>` Class

```cpp
template <typename T>  // T = float or std::complex<float>
class AdaptiveFIR {
public:
    // Constructor
    AdaptiveFIR(std::size_t filter_len, Algorithm alg, Params p = {});

    // Properties
    std::size_t filter_len() const;
    Algorithm algorithm() const;
    const std::vector<T>& weights() const;

    // Parameters (can be changed at runtime)
    float mu() const;
    float eps() const;
    void set_mu(float mu);
    void set_eps(float eps);

    // Weight management
    void set_weights(const std::vector<T>& w);
    void reset_state();

    // Main processing function
    void process(Span<const T> x, Span<const T> d, Span<T> y_out = {});
};
```

### `Algorithm` Enum

```cpp
enum class Algorithm {
    LMS,        // Sample-wise LMS
    NLMS,       // Sample-wise Normalized LMS
    BLOCK_LMS,  // Block LMS (time-domain for M<=32, FFT for M>32)
    BLOCK_NLMS  // Block Normalized LMS
};
```

### `Params` Struct

```cpp
struct Params {
    float mu = 0.01f;              // Step size (learning rate)
    float eps = 1e-6f;             // Regularization (prevents division by zero)
    std::size_t max_nfft = 65536;  // Maximum FFT size cap
};
```

## Performance

### SIMD Acceleration

The library includes hand-optimized SIMD kernels for critical operations:

| Operation | x86_64 (AVX2) | ARM (NEON) |
|-----------|---------------|------------|
| Real dot product | 8 floats/cycle | 4 floats/cycle |
| Complex multiply | 4 complex/cycle | 2 complex/cycle |
| Weight update (FMA) | 8 floats/cycle | 4 floats/cycle |
| FFT freq-domain ops | Vectorized | Vectorized |

### When to Use Each Algorithm

| Scenario | Recommended Algorithm |
|----------|----------------------|
| Real-time, sample-by-sample | `LMS` or `NLMS` |
| Unknown signal scaling | `NLMS` or `BLOCK_NLMS` |
| Large filter (>32 taps) | `BLOCK_LMS` or `BLOCK_NLMS` |
| High throughput, batched | `BLOCK_LMS` or `BLOCK_NLMS` |
| GPU available, very large filter | CUDA variant with `BLOCK_*` |

## Project Structure

```
AdaptiveFiltering/
├── include/adapt/
│   ├── adaptive_fir.hpp      # Main adaptive filter class
│   ├── span.hpp              # Minimal span utility
│   ├── traits.hpp            # Type traits for complex/real
│   ├── smooth_fft.hpp        # FFT size selection
│   ├── fftw_wrap.hpp         # FFTW3 RAII wrapper
│   ├── kernels/
│   │   ├── kernels.hpp       # Unified kernel dispatcher
│   │   ├── kernel_config.hpp # CPU feature detection
│   │   ├── kernel_generic.hpp# Portable C++ kernels
│   │   ├── kernel_avx2.hpp   # AVX2+FMA optimized
│   │   └── kernel_neon.hpp   # ARM NEON optimized
│   └── cuda/
│       ├── cuda_fft.hpp      # cuFFT wrapper
│       └── adaptive_fir_cuda.hpp # GPU-accelerated filter
├── src/
│   ├── adaptive_fir.cpp
│   ├── fftw_wrap.cpp
│   └── cuda/                 # CUDA implementations
├── tests/                    # Unit tests
├── examples/                 # Usage examples
├── gnuradio_wrappers/        # GNU Radio integration
├── cmake/
│   └── adapt_config.hpp.in   # Generated config header
└── CMakeLists.txt
```

## GNU Radio Integration

GNU Radio-compatible `sync_block` wrappers are included:

- `adaptive_fir_ff` - Float input/output
- `adaptive_fir_cc` - Complex input/output

Located in `gnuradio_wrappers/`. These are designed to be dropped into a GNU Radio OOT module and linked against `adapt_filters`.

### Features:
- Two input ports: signal (`x`) and reference (`d`)
- Selectable output: filtered signal (`y`) or error (`e`)
- Runtime parameter updates via setters
- Algorithm switching while preserving weights

## Thread Safety

- **FFTW plan creation/destruction:** Protected by mutex (thread-safe)
- **FFT execution:** Thread-safe (same plan can be used from multiple threads with different data)
- **Filter instances:** NOT thread-safe (use separate instances per thread)

## Examples

Two example programs are included:

1. **`example_system_identification`** - Identifies an unknown system using LMS
2. **`example_noise_canceller`** - Adaptive noise cancellation demonstration

Build and run:
```bash
./build/example_system_identification
./build/example_noise_canceller
```

## Testing

```bash
# Run all tests
ctest --test-dir build

# Run with verbose output
ctest --test-dir build --output-on-failure

# Run specific test
./build/test_lms_system_id
./build/test_simd_kernels
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Contributing

Contributions are welcome! Please ensure:
1. All tests pass (`ctest --test-dir build`)
2. New features include appropriate tests
3. Code follows existing style conventions

## Acknowledgments

- FFTW3 library for high-performance FFT
- NVIDIA for cuFFT and CUDA toolkit
