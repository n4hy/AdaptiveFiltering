# Adaptive FIR Filters (LMS, NLMS, Block LMS, Normalized Block LMS)

This repository implements **single-precision** adaptive FIR filters for **real** and **complex analytic** signals.

Algorithms:
- LMS
- NLMS
- Block LMS (update once per block)
- Normalized Block LMS (scalar block-energy normalization)

For block algorithms with **filter length > 32**, the implementation automatically uses an **FFT overlap-save** path
backed by **FFTW3 single precision** (`fftw3f`). FFT sizes are chosen with small prime factors (2·3·5·7) and bounded
by `max_nfft`.

## Diagrams

### LMS / NLMS signal flow
![LMS Flow](docs/diagrams/lms_flow.svg)

### FFT overlap-save block adaptation
![FFT Overlap-Save](docs/diagrams/fft_overlap_save.svg)

## Complex convention

Filtering uses:
\[
y[n] = \sum_{k=0}^{M-1} \overline{w[k]}\,x[n-k]
\]

Time-domain LMS/NLMS update:
\[
w[k] \leftarrow w[k] + \mu\,\frac{\overline{e[n]}\,x[n-k]}{\|x\|^2 + \varepsilon}
\]

The FFT block update is implemented to be **algebraically consistent** with these conventions (including conjugations).

## Build (Linux)

```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config libfftw3-dev
mkdir -p build
cmake -S . -B build
cmake --build build -j
ctest --test-dir build
```

## GNU Radio integration

A GNU Radio–friendly wrapper (headers + `sync_block` implementations) is included under:
- `gnuradio_wrappers/include/my_adapt/`
- `gnuradio_wrappers/lib/`

These are intended to be dropped into a GNU Radio OOT module and linked against `adapt_filters`.

## License
MIT (see `LICENSE`).
