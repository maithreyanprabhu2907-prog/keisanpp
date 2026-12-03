# `kcore` — Deep Reference

> Complete specification of expression templates, assignment kernels, operators, and elementwise math in [`include/keisan/keisan.hpp`](../../include/keisan/keisan.hpp).
> For the 1-page quick guide, see [docs/kcore.md](../kcore.md).

---

## Table of Contents
- [Mental Model: Lazy AST vs. Eager Evaluation](#mental-model-lazy-ast-vs-eager-evaluation)
- [`assign`](#assign)
- [`assign_into` & `assign_fixed_extent`](#assign_into--assign_fixed_extent)
- [`assign_stream`](#assign_stream)
- [`assign_parallel`](#assign_parallel)
- [Operators (`keisan::ops`)](#operators-keisanops)
  - [Assignment (`<<=`)](#assignment-)
  - [Compound Assignment (`+=`, `-=`, `*=`, `/=`)](#compound-assignment---)
  - [Arithmetic (`+`, `-`, `*`, `/`, unary `+`/`-`)](#arithmetic----unary--)
  - [Rvalue `std::vector&&` Overloads (Eager In-Place)](#rvalue-stdvector-overloads-eager-in-place)
  - [Inner Product (`|`)](#inner-product-)
- [Ternary & Bounds (`fma`, `clamp`, `min`, `max`)](#ternary--bounds-fma-clamp-min-max)
- [Elementwise Math (`abs`, `sqrt`, `exp`, `log`, `sin`, `cos`, `pow`)](#elementwise-math-abs-sqrt-exp-log-sin-cos-pow)

---

## Mental Model: Lazy AST vs. Eager Evaluation

Every arithmetic operator (`+`, `-`, `*`, `/`) on lvalue `VectorOperand`s and every elementwise math function (`fma`, `clamp`, `abs`, `sqrt`, `sin`, etc.) constructs a lightweight, `TriviallyCopyable` expression node (`UnaryExpr`, `BinExpr`, or `TernaryExpr`) that stores:
- **`VecRef<Vec>`**: a non-owning `(const value_type* ptr, std::size_t size)` view for contiguous containers (`std::vector`, `std::span`, `std::array`).
- **`StridedSpan<T>`**: copied by value (`ptr`, `size`, `stride`).
- **`ScalarVal<S>`**: copied by value.

Nothing is computed until the expression is passed to a **sink**:
- `assign`, `assign_into`, `assign_fixed_extent`, `assign_stream`, `assign_parallel`
- `<<=`, `+=`, `-=`, `*=`, `/=`
- Reductions (`sum`, `dot`, `norm`, `reduce_min`, `reduce_max`, `|`)

> **The #1 lifetime trap (`auto`):**
> Because `VecRef` holds a raw pointer, `auto expr = a + b;` does **not** own `a` or `b`. If either `a` or `b` is a temporary container (e.g., `std::array<double, 4>{1, 2, 3, 4}`) or goes out of scope before `assign(out, expr)`, `expr` holds a dangling pointer.

---

## `assign`

```cpp
template<typename T, typename Alloc, VectorOperand Src>
inline void assign(std::vector<T, Alloc>& dst, const Src& src);
```

Evaluates `src` into `dst` in a single fused loop **without heap allocation**.

### Behavior & Invariants
1. **Capacity check (always active):** If `dst.capacity() < src.size()`, throws `std::length_error` (or `assert(false); std::abort();` if `KEISAN_NO_EXCEPTIONS` is defined). This check is **not** disabled by `KEISAN_NO_CHECKS`.
2. **Order of `resize` vs. evaluation (aliasing safety):**
   - If `n < dst.size()`: calls `assign_into(dst.data(), n, src)` **first**, then `dst.resize(n)`. This ensures that if `src` references a subrange of `dst`, `dst` is not truncated before `src` is read.
   - If `n >= dst.size()`: calls `dst.resize(n)` first (zero allocation because `dst.capacity() >= n`), then `assign_into(dst.data(), n, src)`.
3. **Aliasing:** Delegates to `assign_into` (see [Aliasing & Partial Overlap](#aliasing--partial-overlap) below). Exact same-index aliasing (`assign(u, u + 1.0)`) runs in a single fused SIMD pass with no temporary buffer.

### Example: Shrinking a vector from a slice of itself
```cpp
using namespace keisan::ops;
keisan::aligned_vector<double> u(1000, 2.0);
std::span<const double> half(u.data(), 500);

// Safe: assign evaluates `half * 3.0` into u[0..499] BEFORE resizing u to 500.
keisan::assign(u, half * 3.0);
```

---

## `assign_into` & `assign_fixed_extent`

```cpp
template<typename T, VectorOperand Src>
KEISAN_HOST_DEVICE_INLINE void assign_into(T* dst, std::size_t n, const Src& src);

template<std::size_t StaticExtent = std::dynamic_extent, typename T, VectorOperand Src>
KEISAN_HOST_DEVICE_INLINE void assign_fixed_extent(T* dst, std::size_t n, const Src& src);
```

Low-level evaluation entry point writing `n` elements into raw pointer `dst`. Annotated `KEISAN_HOST_DEVICE_INLINE` (`SYCL_EXTERNAL` + force-inline), making it usable in `constexpr` contexts (when `src` is `constexpr`-compatible) and inside SYCL device kernels.

### Parameters & Preconditions
- `dst`: Non-null pointer to at least `n` writable elements of type `T` (unless `n == 0`).
- `n`: Element count. Must equal `src.size()`. If `n != src.size()`, throws `std::invalid_argument` (or aborts under `KEISAN_NO_EXCEPTIONS`, or `assert`s on SYCL device). **Not** disabled by `KEISAN_NO_CHECKS`.
- `StaticExtent`: When known at compile time (e.g., passed automatically by `<<=` on `std::array<T, N>` or `std::span<T, Extent>`), lets the compiler unroll/eliminate dynamic loop bounds.

### Aliasing & Partial Overlap
`assign_fixed_extent` checks `detail::has_partial_overlap(storage, dst_begin, dst_end, sizeof(T))`:
- **No overlap** or **exact same-index aliasing** (`src_ptr == dst_ptr && sizeof(SrcT) == sizeof(T)` and `stride == 1` for `StridedSpan`): evaluates directly into `dst` in one pass.
- **Partial overlap** (e.g. shifted span `assign_into(u.data() + 1, n - 1, std::span(u.data(), n - 1))`, overlapping `StridedSpan` with `stride != 1`, or mismatched element sizes):
  - If `n <= STACK_BUF_CAP` (`1024` on host, `128` on SYCL device): buffers into a stack array `T local_buf[STACK_BUF_CAP]`, then copies to `dst`.
  - If `n > STACK_BUF_CAP`:
    - On host (default): allocates a temporary `std::vector<T>(n)`.
    - With `KEISAN_STRICT_ZERO_MALLOC`: throws `std::bad_alloc` (or aborts under `KEISAN_NO_EXCEPTIONS`).
    - On SYCL device: triggers `KEISAN_DEVICE_ASSERT(false, ...)`.

### Execution Path
1. If `KEISAN_HAS_STD_SIMD` is defined, `T` is `float` or `double`, and `detail::can_eval_simd_v<Storage, std::simd::vec<T>>` is true: loops in chunks of `W = std::simd::vec<T>::size()` using `eval_simd<V>(i)` and `std::simd::unchecked_store`, followed by a scalar tail.
2. Otherwise: executes a scalar loop annotated with `KEISAN_PRAGMA_SIMD` (`GCC ivdep` / `clang loop vectorize(assume_safety)` / `loop(ivdep)` / `omp simd`).

---

## `assign_stream`

```cpp
template<typename T, typename Alloc, VectorOperand Src>
inline void assign_stream(std::vector<T, Alloc>& dst, const Src& src);
```

Evaluates `src` into `dst` using **non-temporal streaming stores** (`_mm256_stream_pd` / `_mm256_stream_ps` on AVX, `_mm_stream_pd` / `_mm_stream_ps` on SSE2) to bypass the CPU cache hierarchy.

### Behavior & Requirements
- **Zero-malloc check:** Throws `std::length_error` if `dst.capacity() < src.size()`.
- **Any overlap falls back to `assign`:** Non-temporal stores with `KEISAN_RESTRICT` cannot safely alias `src` at all. `assign_stream` passes `dst_elem_size = 0` to `has_partial_overlap`, so **even exact aliasing** (`assign_stream(u, u + 1.0)`) automatically falls back to `assign(dst, src)`.
- **Alignment peeling:** For `double` and `float` on AVX/SSE2, `assign_stream` executes scalar writes for leading unaligned elements until `p + i` is 32-byte aligned (AVX) or 16-byte aligned (SSE2), then streams aligned vectors, then runs a scalar tail, and finishes with `_mm_sfence()`.
- **Non-`float`/`double` or non-x86:** Falls back to a `KEISAN_PRAGMA_SIMD` scalar loop.

> **When NOT to use `assign_stream`:**
> Streaming stores bypass L1/L2/L3 cache and issue an `_mm_sfence()`. If `dst` fits in cache, or if you read `dst` shortly after writing it, `assign_stream` forces a cold RAM round-trip and will be **much slower** than `assign()`. Reserve it for multi-megabyte write-only outputs.

---

## `assign_parallel`

```cpp
template<typename T, typename Alloc, VectorOperand Src>
inline void assign_parallel(std::vector<T, Alloc>& dst, const Src& src);
```

Multi-threaded evaluation using OpenMP (`_OPENMP`).

### Dispatch Rules
1. **Strict zero-malloc check:** Only checks `dst.capacity() < n` if `KEISAN_STRICT_ZERO_MALLOC` is defined. Otherwise, `dst.resize(n)` may allocate if `dst` is too small.
2. **Automatic fallback to `assign(dst, src)`** if any of:
   - `has_partial_overlap` is true,
   - `n < 131072` (avoids OpenMP fork/join overhead on small arrays),
   - `_OPENMP` is not defined,
   - `n > std::numeric_limits<std::int64_t>::max()`.
3. **Parallel execution:** Splits `[0, n)` into contiguous chunks across `omp_get_num_threads()` threads inside a `KEISAN_NOINLINE` helper (`assign_par_omp_impl`). Each thread runs a `std::simd::vec<T>` loop (when `KEISAN_HAS_STD_SIMD` and `can_eval_simd_v` hold for `float`/`double`) plus a scalar tail.

---

## Operators (`keisan::ops`)

All operators live in `keisan::inline namespace ops`. Because `std::vector`, `std::span`, and `std::array` reside in `namespace std`, ADL will **not** find `keisan::ops` when all operands are STL containers. Write `using namespace keisan::ops;` in the function/scope where you use them.

### Assignment (`<<=`)
```cpp
dst <<= src;
```
Overloaded for:
- `std::vector<T, Alloc>&` — calls `detail::assign_zero_malloc` (throws `std::length_error` if `dst.capacity() < src.size()`).
- `std::span<T, Extent>` — checks size equality (`KEISAN_CHECK_SIZE_EQ`) and calls `assign_fixed_extent<Extent>`.
- `std::array<T, N>&` — checks size equality (`KEISAN_CHECK_SIZE_EQ`) and calls `assign_fixed_extent<N>`.

*Note:* `StridedSpan` does not have an `operator<<=` overload.

### Compound Assignment (`+=`, `-=`, `*=`, `/=`)
Overloaded for `std::vector<T, Alloc>&`, `std::span<T, Extent>`, and `std::array<T, N>&`, with either:
- a `VectorOperand` RHS (`dst += rhs`), or
- a `Scalar` RHS (`dst *= 2.0`).

**Implementation details:**
- `std::vector`, `std::span`, and `std::array` require `detail::is_valid_numeric_v<T>` (excludes `bool`).
- Scalar RHS variants are `noexcept` and dispatch to `apply_scalar_inplace_ptr`, using `std::simd::vec<T>` for `float`/`double`.
- Vector RHS variants check `KEISAN_CHECK_SIZE_EQ` and handle partial overlap via the same stack/heap buffering logic as `assign_into`.
- *Note:* `StridedSpan` does not have `+=`/`-=`/`*=`/`/=` overloads.

### Arithmetic (`+`, `-`, `*`, `/`, unary `+`/`-`)
- Unary `+arg`, `-arg`: returns `UnaryExpr` (`constexpr`, `[[nodiscard]]`).
- Binary `lhs + rhs`, `lhs - rhs`, `lhs * rhs`, `lhs / rhs`: overloaded for `(VectorOperand, VectorOperand)`, `(VectorOperand, Scalar)`, and `(Scalar, VectorOperand)`. Returns `BinExpr` (`constexpr`, `[[nodiscard]]`).

### Rvalue `std::vector&&` Overloads (Eager In-Place)
`keisan::ops` provides dedicated overloads whenever **at least one operand is an rvalue `std::vector<T, Alloc>&&`**:
- Unary: `-(std::vector&& v)` negates `v` in-place and returns `std::vector` by value (`noexcept`); `+(std::vector&& v)` returns `std::move(v)`.
- Binary (`+`, `-`, `*`, `/`):
  - `(std::vector&& lhs, const Rhs& rhs)` -> mutates `lhs` in-place, returns `std::move(lhs)`.
  - `(const Lhs& lhs, std::vector&& rhs)` -> mutates `rhs` in-place (`lhs - rhs` computes `lhs[i] - rhs[i]` into `rhs[i]`), returns `std::move(rhs)`.
  - `(std::vector&& lhs, std::vector&& rhs)` -> mutates `lhs` in-place, returns `std::move(lhs)`.
  - `(std::vector&&, Scalar)` and `(Scalar, std::vector&&)` -> mutates the rvalue vector in-place, returns `std::move(...)` (`noexcept`).

> **Subtle consequence:**
> Unlike lvalue expressions, rvalue `std::vector&&` operations are **eager**, not lazy:
> - `auto x = make_vec() + b;` has type `std::vector<double>`, whereas `auto x = a + b;` has type `BinExpr<...>`.
> - In `out <<= make_vec() + b * c;`, `b * c` is lazy, `make_vec() + (b * c)` eagerly evaluates into the temporary `std::vector`, and `<<=` copies it into `out` (two passes instead of one).

### Inner Product (`|`)
```cpp
template<VectorOperand Lhs, VectorOperand Rhs>
[[nodiscard]] constexpr auto operator|(const Lhs& lhs, const Rhs& rhs);
```
Equivalent to `keisan::dot(lhs, rhs)` (uses the default `FAST` policy).

---

## Ternary & Bounds (`fma`, `clamp`, `min`, `max`)

### `fma`
```cpp
[[nodiscard]] constexpr auto fma(const A& a, const B& b, const C& c);
```
Builds a lazy `TernaryExpr<OpFma, ...>` representing $a \cdot b + c$.
- **7 overloads** cover every `(VectorOperand / Scalar)` combination with at least one `VectorOperand`.
- **Evaluation:** For floating-point `std::common_type_t<A, B, C>`, uses `std::fma` at runtime (single rounding, hardware FMA when available) and falls back to `a * b + c` inside `if consteval` or for integral/complex types.

### `clamp`
```cpp
template<typename V, typename Lo, typename Hi>
    requires VectorOperand<V> &&
             (VectorOperand<Lo> || Scalar<Lo>) &&
             (VectorOperand<Hi> || Scalar<Hi>)
[[nodiscard]] constexpr auto clamp(const V& v, const Lo& lo, const Hi& hi);
```
Builds a lazy `TernaryExpr<OpClamp, ...>` computing `v < lo ? lo : (v > hi ? hi : v)`. Both `lo` and `hi` can independently be either scalars or vectors.

### `min` / `max`
```cpp
[[nodiscard]] constexpr auto min(const Lhs& lhs, const Rhs& rhs); // (Vec, Vec), (Vec, Scalar), (Scalar, Vec)
[[nodiscard]] constexpr auto max(const Lhs& lhs, const Rhs& rhs); // (Vec, Vec), (Vec, Scalar), (Scalar, Vec)
```
Lazy `BinExpr` computing `l < r ? l : r` (`min`) and `l > r ? l : r` (`max`).

---

## Elementwise Math (`abs`, `sqrt`, `exp`, `log`, `sin`, `cos`, `pow`)

All functions below return lazy `UnaryExpr` / `BinExpr` nodes (`[[nodiscard]]`).

| Function | `constexpr`? | Notes |
|---|---|---|
| `abs(arg)` | Yes | `std::abs` for `std::complex`; branchless/ternary for float; unsigned negation `U{0} - static_cast<U>(x)` for signed ints (avoids signed-overflow UB on `INT_MIN`); identity for unsigned ints. |
| `sqrt(arg)` | No | Calls `std::sqrt` via ADL. |
| `exp(arg)` | No | Calls `std::exp` via ADL. |
| `log(arg)` | No | Calls `std::log` via ADL. |
| `sin(arg)` | No | Calls `std::sin` via ADL. |
| `cos(arg)` | No | Calls `std::cos` via ADL. |
| `pow(base, exp)` | No | Overloaded for `(Vec, Vec)`, `(Vec, Scalar)`, `(Scalar, Vec)`. Calls `std::pow` via ADL. |
