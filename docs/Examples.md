> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · **Examples** · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · [👁️ views](views.md) · [🕸️ sparse](sparse.md) · [Benchmarks](Benchmarks.md) · [Verification](Verification.md)

# Curated Examples

Short, copy-pasteable recipes for common tasks.  
Runnable programs for most of these live in [`examples/`](../examples/).

---

## 1. Fused Vector Math (Zero Temp Vectors)
Combine `+`, `*`, `fma`, and `clamp` into one SIMD loop without allocating temporary vectors.  
*Runnable:* [`01_fused_expressions.cpp`](../examples/01_fused_expressions.cpp)

```cpp
#include <keisan/keisan.hpp>

int main() {
    using namespace keisan::ops; // required: ADL does not find operators for STL containers/scalars

    keisan::aligned_vector<double> a(1024, 2.0), b(1024, 3.0), c(1024, 1.5), out(1024);

    // Evaluates clamp(a * b - c, 0, 10) in a single pass
    keisan::assign(out, keisan::clamp(keisan::fma(a, b, -c), 0.0, 10.0));
    out += 0.5 * c;
}
```

---

## 2. Zero-Malloc Time-Stepping Loop
Pre-allocate one `WorkspaceArena` before your simulation loop and reuse it on every step.  
*Runnable:* [`02_zero_malloc_rk.cpp`](../examples/02_zero_malloc_rk.cpp)

```cpp
#include <keisan/keisan.hpp>

int main() {
    using namespace keisan::ops;

    constexpr std::size_t n = 512;
    keisan::aligned_vector<double> u(n, 1.0), rhs(n, 0.25);
    keisan::WorkspaceArena arena(64 * 1024); // allocate once

    for (int step = 0; step < 100; ++step) {
        arena.reset(); // instant rewind, 0 heap allocations
        auto k1  = arena.allocate<double>(n);
        auto tmp = arena.allocate<double>(n);

        keisan::assign_into(k1.data(), n, rhs * 2.0);
        keisan::assign_into(tmp.data(), n, u + 0.5 * k1);
        u += 0.1 * tmp;
    }
}
```

---

## 3. Slice Interleaved Data Without Copying
Use `StridedSpan` to read one component (like `y` from `[x0, y0, z0, x1, y1, z1, ...]`) directly in expressions and reductions.

```cpp
#include <keisan/keisan.hpp>
#include <vector>

int main() {
    std::vector<double> xyz(300, 1.0); // 100 points: (x, y, z)
    keisan::StridedSpan<double> y(xyz.data() + 1, 100, 3);

    double y_sum  = keisan::sum(y);
    double y_norm = keisan::norm_l2(y);
}
```

---

## 4. Fast vs. Bit-Identical Reductions
Use `FAST` for maximum speed, `REPRODUCIBLE` when results must match bit-for-bit across different CPUs, or `*_parallel` for multi-core OpenMP.  
*Runnable:* [`05_repro_openmp.cpp`](../examples/05_repro_openmp.cpp)

```cpp
#include <keisan/keisan.hpp>
#include <vector>

int main() {
    std::vector<double> x(4096, 0.1), y(4096, 0.2);

    double fast  = keisan::dot(x, y);        // fastest SIMD
    double repro = keisan::dot_reproducible(x, y);  // bit-identical everywhere
    double par   = keisan::dot_parallel(x, y);    // multi-core OpenMP
}
```

---

## 5. 3D Grid Contraction (Sum-Factorization)
Apply a 1D operator along X, Y, and Z on a 3D `(N, N, N)` block.  
*Runnable:* [`03_sum_factorization.cpp`](../examples/03_sum_factorization.cpp)

```cpp
#include <keisan/keisan.hpp>
#include <vector>

int main() {
    constexpr std::size_t N = 4;
    std::vector<double> D(N * N, 0.0), in(N * N * N, 1.0), tmp(N * N * N), out(N * N * N);
    for (std::size_t i = 0; i < N; ++i) D[i * N + i] = 2.0;

    keisan::contract_axis<keisan::Axis::X, N>(D.data(), in.data(), out.data(), N, N, N);
    keisan::contract_axis<keisan::Axis::Y, N>(D.data(), out.data(), tmp.data(), N, N, N);
    keisan::contract_axis<keisan::Axis::Z, N>(D.data(), tmp.data(), out.data(), N, N, N);
}
```

---

## 6. Batched Small Linear Solves (Factor Once, Solve Many)
Solve thousands of small $N \times N$ systems in parallel across SIMD lanes. Use `lu_factor_batched_soa` + `lu_solve_batched_soa` when solving multiple right-hand sides.  
*Runnable:* [`04_batched_imex.cpp`](../examples/04_batched_imex.cpp)

```cpp
#include <keisan/keisan.hpp>
#include <array>
#include <vector>

int main() {
    constexpr std::size_t N = 3, E = 16;
    std::vector<double> A(N * N * E, 0.0), lu(N * N * E, 0.0);
    std::vector<double> b(N * E, 1.0), x(N * E, 0.0);
    std::vector<int> piv(N * E, 0);

    std::array<const double*, N * N> Ap{};
    std::array<double*, N * N> LUp{};
    std::array<const double*, N> bp{};
    std::array<double*, N> xp{};
    std::array<int*, N> pivp{};

    for (std::size_t i = 0; i < N * N; ++i) {
        Ap[i]  = A.data() + i * E;
        LUp[i] = lu.data() + i * E;
    }
    for (std::size_t i = 0; i < N; ++i) {
        bp[i]   = b.data() + i * E;
        xp[i]   = x.data() + i * E;
        pivp[i] = piv.data() + i * E;
    }
    for (std::size_t e = 0; e < E; ++e)
        for (std::size_t r = 0; r < N; ++r)
            A[(r * N + r) * E + e] = 4.0 + static_cast<double>(r);

    // One-shot solve:
    keisan::solve_batched_soa<N>(Ap.data(), bp.data(), xp.data(), E);

    // Or factor once and reuse for multiple RHS:
    keisan::lu_factor_batched_soa<N>(Ap.data(), LUp.data(), pivp.data(), E);
    keisan::lu_solve_batched_soa<N>(LUp.data(), pivp.data(), bp.data(), xp.data(), E);
}
```

---

## 7. Huge Arrays Straight to RAM (`assign_stream`)
For multi-megabyte write-only arrays that exceed CPU cache, skip the cache with `assign_stream`.

```cpp
#include <keisan/keisan.hpp>

int main() {
    using namespace keisan::ops;
    constexpr std::size_t n = 1 << 22; // ~32 MB per vector
    keisan::aligned_vector<double> a(n, 1.0), b(n, 2.0), out(n);

    keisan::assign_stream(out, a * 0.5 + b);
}
```

---

## 8. Compile-Time (`constexpr`) Expressions
Expression construction for core arithmetic (`+`, `-`, `*`, `/`) and `fma`, `clamp`, `min`, `max`, `abs`, `conj`; element indexing; and reductions (`sum`, `dot`, `norm_l2_squared`) work inside `constexpr` functions and `static_assert`. `<cmath>`-style helpers (`sqrt`, `sin`, etc.) and runtime sinks (`assign_into`, `assign`, `<<=`) are not `constexpr`.

```cpp
#include <keisan/keisan.hpp>
#include <array>

inline constexpr std::array<double, 4> a{1.0, 2.0, 3.0, 4.0};
inline constexpr std::array<double, 4> b{2.0, 2.0, 2.0, 2.0};

consteval double check_math() {
    using namespace keisan::ops;
    constexpr auto expr = a * b + 1.0;
    static_assert(expr[0] == 3.0 && expr[3] == 9.0);
    return keisan::sum(expr); // (3 + 5 + 7 + 9) = 24
}

static_assert(check_math() == 24.0);
```
