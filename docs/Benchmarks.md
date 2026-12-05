> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · **Benchmarks**

# Benchmarks & Roofline

`keisan++` ships with [`benchmarks/regression_bench.cpp`](../benchmarks/regression_bench.cpp) to check both speed and correctness.

---

## Run It

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DKEISAN_BUILD_BENCHMARKS=ON -DCMAKE_CXX_FLAGS="-O3 -mavx2 -mfma"
cmake --build build --target regression_bench -j
./build/regression_bench --quick
```

Every run checks:
- **`MUTATION=OK`** — Output buffers were actually written (compiler didn't optimize the loop away).
- **`IMPOSSIBLE_COUNT=0`** — Numbers stay within the CPU's physical hardware limits.
- **Accuracy** — Results match a plain scalar reference before timing starts.

---

## Measured Numbers (GCC 16.2.1, `-O3 -mavx2 -mfma`, Ryzen 5 5500)

- **Full run (`n = 1 << 22`)**: Arrays exceed the 16 MB L3 cache, so speed is limited by RAM bandwidth.
- **Quick run (`--quick`, `n = 1 << 20`)**: Arrays fit in L3 cache.

### Full Run (RAM-bound)

| Benchmark | Speed | Notes |
|---|---:|---|
| `PEAK_GFLOPS` (hardware ceiling) | **54.29 GFLOPS** | 8×4 AVX2 FMA lanes |
| `PEAK_COPY_GBPS` (STREAM copy) | **25.73 GB/s** | RAM-bound |
| `STREAM_AXPY` | **40.20 GB/s** | 2 reads + 1 write |
| `STREAM_NON_TEMPORAL_GBPS` (`assign_stream`) | **38.20 GB/s** | Skips cache on huge writes |
| `DOT_PAR` (12 threads, OpenMP) | **29.19 GB/s** | Multi-core RAM-saturated |
| `DOT_REPRO` | **15.58 GB/s** | Bit-identical order |
| `MATVEC_NP64` | **24.48 GFLOPS** | Runtime size |
| `MATVEC_FIXED_NP20` | **21.43 GFLOPS** | Compile-time size |
| `SOLVE3_MELEM_S` (`solve_batched_soa<3>`) | **207.62 MElem/s** | Batched 3×3 solves |
| `SOLVE4_MELEM_S` (`solve_batched_soa<4>`) | **61.68 MElem/s** | Batched 4×4 solves |
| `SOLVE6_MELEM_S` (`solve_batched_soa<6>`) | **15.57 MElem/s** | Batched 6×6 solves |

### Quick Run (L3-cache-bound)

| Benchmark | Speed | Notes |
|---|---:|---|
| `PEAK_GFLOPS` (hardware ceiling) | **54.41 GFLOPS** | 8×4 AVX2 FMA lanes |
| `STREAM_AXPY` | **86.61 GB/s** | Fits in L3 cache |
| `DOT_PAR` (12 threads, OpenMP) | **211.53 GB/s** | Multi-core in L3 cache |
| `STREAM_NON_TEMPORAL_GBPS` (`assign_stream`) | **2.66 GB/s** | Don't use `assign_stream` for small arrays |
