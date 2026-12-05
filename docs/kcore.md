> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · **🟦 kcore** · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · [Benchmarks](Benchmarks.md)

# 🟦 `kcore` — Vector Math & Assignment

Write normal math like `u + 0.5 * f`. `keisan` combines the whole formula into **one fast loop** without creating temporary vectors.

| Name | What it does |
|---|---|
| [`assign`](#assign) | Compute an expression into a `vector` (never allocates) |
| [`assign_into`](#assign_into) | Compute an expression into a raw pointer (`constexpr` & GPU safe) |
| [`assign_stream`](#assign_stream) | Write huge arrays straight to RAM (skips CPU cache) |
| [`assign_parallel`](#assign_parallel) | Multi-threaded `assign` using OpenMP |
| [`+=`, `-=`, `*=`, `/=`](#compound-assignment) | Update a `vector`, `span`, or `array` in place |
| [`+`, `-`, `*`, `/`](#arithmetic-operators) | Build vector math formulas with zero temp allocations |
| [`fma`](#fma) | Compute `a * b + c` in one step |
| [`clamp`](#clamp) | Clamp values between `lo` and `hi` |
| [`abs`, `sqrt`, `sin`, `cos`, `exp`, `log`, `pow`](#elementwise-math) | Elementwise math functions |

---

## `assign`
```cpp
void assign(std::vector<T>& dst, const Expr& src);
```
Computes `src` and writes the result into `dst` without allocating memory.

```cpp
using namespace keisan::ops;
keisan::aligned_vector<double> u(1024, 1.0), f(1024, 2.0), out(1024);
keisan::assign(out, u + 0.5 * f);
```

<details>
<summary>Notes</summary>

- Throws `std::length_error` if `dst.capacity() < src.size()`.
- Safe if `dst` also appears on the right side (e.g. `assign(u, u + 1.0)`).

</details>

---

## `assign_into`
```cpp
void assign_into(T* dst, std::size_t n, const Expr& src);
```
Same as `assign`, but writes to a raw pointer. Works in `constexpr` and inside SYCL GPU kernels.

```cpp
double buf[256];
keisan::assign_into(buf, 256, u * 2.0 - f);
```

<details>
<summary>Notes</summary>

- `dst` must have room for at least `n` elements, and `src.size()` must equal `n`.

</details>

---

## `assign_stream`
```cpp
void assign_stream(std::vector<T>& dst, const Expr& src);
```
Writes results straight to RAM, skipping the CPU cache. Use this **only** for huge write-only arrays (several MB) that you won't read right away.

```cpp
keisan::aligned_vector<double> big(1 << 22);
keisan::assign_stream(big, a * b + c);
```

<details>
<summary>Notes</summary>

- `dst` must be 32-byte aligned on AVX (`aligned_vector<T>` handles this for you).
- For smaller arrays that fit in cache, `assign()` is much faster.

</details>

---

## `assign_parallel`
```cpp
void assign_parallel(std::vector<T>& dst, const Expr& src);
```
Splits `assign` across CPU cores with OpenMP. Automatically falls back to single-core `assign()` for small arrays (`n < 131072`).

```cpp
keisan::assign_parallel(out, keisan::sin(u) * keisan::exp(-f));
```

<details>
<summary>Notes</summary>

- Link `OpenMP::OpenMP_CXX` in CMake to enable multi-threading.
- Resizes `dst` if needed, unless `KEISAN_STRICT_ZERO_MALLOC` is defined.

</details>

---

## Compound Assignment
```cpp
dst <<= expr;  dst += expr;   dst -= expr;   dst *= expr;   dst /= expr;
```
Assigns or updates `std::vector`, `std::span`, `StridedSpan`, or `std::array` in place in one SIMD loop.

```cpp
using namespace keisan::ops;
u += 0.1 * rhs;    // no temporary vector
u *= 0.5;
u += u * 0.25;     // self-update is safe
```

---

## Arithmetic Operators
```cpp
a + b   a - b   a * b   a / b   -a   +a
```
Available via `using namespace keisan::ops;`. They build a formula without running a loop or allocating memory until you call `assign`, `assign_into`, `+=`, `sum`, or `dot`.

```cpp
using namespace keisan::ops;
auto formula = (a + b) * 0.5 - c;
```

---

## `fma`
```cpp
fma(a, b, c)   // computes a * b + c
```
Fused multiply-add. Mixes vectors and scalars freely.

```cpp
keisan::assign(out, keisan::fma(0.5, f, u));
```

---

## `clamp`
```cpp
clamp(v, lo, hi)
```
Clamps every element of `v` between `lo` and `hi` (each can be a vector or scalar).

```cpp
keisan::assign(out, keisan::clamp(u, 0.0, 1.0));
```

---

## Elementwise Math
```cpp
abs(x)   sqrt(x)   sin(x)   cos(x)   tan(x)   tanh(x)
exp(x)   expm1(x)  log(x)   log1p(x) pow(base, exp)
atan2(y, x)        copysign(mag, sgn)
```
Applies standard math functions element-by-element inside the same fused loop.

```cpp
using namespace keisan::ops;
keisan::assign(out, keisan::sqrt(u * u + f * f));
```
