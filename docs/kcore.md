> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · **🟦 kcore** · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · [👁️ views](views.md) · [🕸️ sparse](sparse.md) · [Benchmarks](Benchmarks.md) · [Verification](Verification.md)

# 🟦 `kcore` — Vector Math & Assignment

> Deep operator, assignment, math, and SIMD reference: [docs/reference/kcore.md](reference/kcore.md).

Write normal math like `u + 0.5 * f`. `keisan` combines the whole formula into **one fast loop** without creating temporary vectors.

| Name | What it does |
|---|---|
| [`assign`](#assign) | Compute an expression into a `vector`, `array`, `span`, or `StridedSpan` |
| [`assign_into`](#assign_into) | Compute an expression into a raw pointer (SYCL GPU safe; runtime only) |
| [`assign_stream`](#assign_stream) | Write huge arrays straight to RAM (skips CPU cache) |
| [`assign_parallel`](#assign_parallel) | Multi-threaded `assign` using OpenMP |
| [`noalias`](#noalias--evaluator_traits) | Opt-in disjoint-destination proxy skipping runtime overlap detection |
| [`evaluator_traits`](#noalias--evaluator_traits) | Lightweight compile-time contiguity, stride, alignment, cost, and unroll traits |
| [`+=`, `-=`, `*=`, `/=`](#compound-assignment) | Update a `vector`, `span`, `StridedSpan`, or `array` in place |
| [`+`, `-`, `*`, `/`](#arithmetic-operators) | Build vector math formulas with zero temp allocations |
| [`fma`](#fma) | Compute `a * b + c` in one step |
| [`clamp`](#clamp) | Clamp values between `lo` and `hi` |
| [`abs`, `sqrt`, `sin`, `cos`, `exp`, `log`, `pow`](#elementwise-math) | Elementwise math functions |

---

## `assign`
```cpp
void assign(std::vector<T>& dst, const Expr& src);
```
Computes `src` and writes the result into `dst` without allocating expression temporaries. Pass a `WorkspaceArena&` to cover partial-overlap scratch without heap allocation.

```cpp
using namespace keisan::ops;
keisan::aligned_vector<double> u(1024, 1.0), f(1024, 2.0), out(1024);
keisan::assign(out, u + 0.5 * f);
```

<details>
<summary>Notes</summary>

- Throws `std::length_error` if `dst.capacity() < src.size()` (reporting `destination capacity <cap> < source size <req>; call dst.reserve(<req>) first`), even when `KEISAN_NO_CHECKS` is defined.
- Safe if `dst` also appears on the right side (e.g. `assign(u, u + 1.0)`). When shrinking, evaluation runs before `resize()`.
- Overloads also accept `std::array`, `std::span`, and `StridedSpan` (each with an optional `WorkspaceArena&` for partial-overlap scratch).

</details>

---

## `assign_into`
```cpp
void assign_into(T* dst, std::size_t n, const Expr& src);
```
Same as `assign`, but writes to a raw pointer. Works inside SYCL GPU kernels. Runtime only: arithmetic expression construction (`+`, `-`, `*`, `/`, `fma`, `clamp`, `min`, `max`, `abs`, `conj`) and reductions are `constexpr`; `assign`/`assign_into` and math helpers such as `sqrt`/`sin` are not.

```cpp
double buf[256];
keisan::assign_into(buf, 256, u * 2.0 - f);
```

<details>
<summary>Notes</summary>

- `dst` must have room for at least `n` elements, and `src.size()` must equal `n`.
- With checks disabled (`KEISAN_NO_CHECKS`), a size mismatch is undefined behavior.
- Partial overlap uses a stack buffer, optional scratch/arena, then heap fallback (or errors under `KEISAN_STRICT_ZERO_MALLOC`).

</details>

---

## `assign_stream`
```cpp
void assign_stream(std::vector<T>& dst, const Expr& src);
void assign_stream(std::span<T> dst, const Expr& src);
```
Writes results straight to RAM, skipping the CPU cache, on x86 `float`/`double` builds. Use this **only** for huge write-only arrays (several MB) that you won't read right away.

```cpp
keisan::aligned_vector<double> big(1 << 22);
keisan::assign_stream(big, a * b + c);
```

<details>
<summary>Notes</summary>

- No destination alignment precondition: leading elements are peeled to the 64/32/16-byte boundary automatically.
- Partial overlap falls back to `assign()`. Exact aliasing still streams without `restrict`.
- For smaller arrays that fit in cache, `assign()` is much faster.

</details>

---

## `assign_parallel`
```cpp
void assign_parallel(std::vector<T>& dst, const Expr& src);
void assign_parallel(std::span<T> dst, const Expr& src);
```
Splits `assign` across CPU cores with OpenMP. Automatically falls back to single-core evaluation for small arrays (`n < 131072`), partial overlap, or builds without OpenMP.

```cpp
keisan::assign_parallel(out, keisan::sin(u) * keisan::exp(-f));
```

<details>
<summary>Notes</summary>

- Link `OpenMP::OpenMP_CXX` in CMake to enable multi-threading.
- `std::vector`: without `KEISAN_STRICT_ZERO_MALLOC`, `resize()` may allocate if capacity is too small. With it, a capacity shortfall throws `std::length_error`.

</details>

---

## `noalias` & `evaluator_traits`
```cpp
keisan::noalias(dst) <<= expr;
keisan::noalias(dst) += expr;   // also -=, *=, /=
```
Returns a lightweight, non-owning, `TriviallyCopyable` `NoAliasProxy<Dst>` for mutable `std::vector`, `std::array`, `std::span`, `StridedSpan`, and view destinations (`MatrixView`, `TensorView3D`, `TensorViewND`, `DynTensorView`, `TriangularView`). Assigning through `noalias(dst)` skips runtime overlap classification, retains shape/capacity validation, and asserts disjointness via `KEISAN_ASSERT_NO_ALIAS` / `KEISAN_ASSERT_ND_NO_ALIAS` in checked debug builds (compiling to zero extra overhead under `KEISAN_NO_CHECKS` / `NDEBUG`). Non-`noalias` assignments keep full runtime overlap protection.

`keisan::evaluator_traits<Expr>` exposes compile-time `is_contiguous`, `has_unit_inner_stride`, `alignment`, `cost_hint`, `unroll_hint`, `is_trivially_copyable`, `is_sycl_compatible`, and `static_extent` for AST operands without breaking `TriviallyCopyable` / SYCL capture.

---

## Compound Assignment
```cpp
dst <<= expr;  dst += expr;   dst -= expr;   dst *= expr;   dst /= expr;
```
Assigns or updates `std::vector`, `std::span`, `StridedSpan`, or `std::array` in place in one fused pass. `StridedSpan` assignment evaluates SIMD chunks into a stack buffer and scatters lanes when eligible; strided compound updates use scalar loops. Its overlap path uses the scratch ladder. Scalar RHS updates follow native common-type semantics, preserving common-type arithmetic before converting back on store rather than narrowing the scalar before SIMD.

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
Available via `using namespace keisan::ops;`. They build a lazy, `constexpr` formula without running a loop or allocating memory until you call `assign`, `assign_into`, `<<=`, `+=`, `sum`, `dot`, `dot_conj`, or `expr.eval()`. Rvalue `std::array` operands are rejected at compile time. Same-type rvalue `std::vector&&` operations evaluate eagerly in place; mixed-type rvalue vectors build a lazy AST owning the moved buffer.

> **Namespace & sinks:** ADL does not find `keisan::ops` operators for `std::vector`, `std::array`, `std::span`, or scalars, so add `using namespace keisan::ops;` when writing `+`, `-`, `*`, `/`, or `<<=`. Qualified named calls (`keisan::assign`, `keisan::fma`, `keisan::dot`, `keisan::dot_conj`, `keisan::sqrt`) work without it. `out = expr` is not supported for `std::vector` (`operator=` is member-only); use `keisan::assign(out, expr)` or `out <<= expr`.

```cpp
using namespace keisan::ops;
auto formula = (a + b) * 0.5 - c;
```

---

## `fma`
```cpp
fma(a, b, c)   // computes a * b + c
```
Fused multiply-add. Mixes vectors and scalars freely; at least one operand must be a vector.

```cpp
keisan::assign(out, keisan::fma(0.5, f, u));
```

<details>
<summary>Notes</summary>

- At runtime, scalar evaluation uses single-rounding `std::fma`; SIMD uses backend `simd::fma` (hardware FMA only when available).
- During constant evaluation, scalar `fma` uses `a * b + c` (two roundings).

</details>

---

## `clamp`
```cpp
clamp(v, lo, hi)
```
Clamps every element of vector `v` between `lo` and `hi` (`lo` and `hi` can each be a vector or scalar).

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
Applies standard math functions element-by-element inside the same fused loop. Mixed-type vector leaves and unsupported operations fall back to the scalar loop for the whole expression. The full list is in [docs/reference/kcore.md](reference/kcore.md#elementwise-math).

```cpp
using namespace keisan::ops;
keisan::assign(out, keisan::sqrt(u * u + f * f));
```
