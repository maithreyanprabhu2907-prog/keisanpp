# `kcore` — Deep Reference

> Complete specification of expression templates, assignment kernels, operator overloading, and elementwise math in [`include/keisan/core/`](../../include/keisan/core/).
> For the 1-page quick guide, see [docs/kcore.md](../kcore.md). For backend details and macros, see [docs/ksimd.md](../ksimd.md).

---

## Table of Contents
- [Mental Model: Lazy AST vs. Eager Evaluation](#mental-model-lazy-ast-vs-eager-evaluation)
- [Operands & Concepts](#operands--concepts)
- [Assignment Sinks](#assignment-sinks)
  - [`assign`](#assign)
  - [`assign_into` & `assign_fixed_extent`](#assign_into--assign_fixed_extent)
  - [Aliasing & Partial Overlap](#aliasing--partial-overlap)
  - [`assign_stream`](#assign_stream)
  - [`assign_parallel`](#assign_parallel)
- [Operators (`keisan::ops`)](#operators-keisanops)
  - [Namespace & Overload Resolution](#namespace--overload-resolution)
  - [Assignment (`<<=`)](#assignment-)
  - [Compound Assignment (`+=`, `-=`, `*=`, `/=`)](#compound-assignment---)
  - [Arithmetic Operators (`+`, `-`, `*`, `/`, unary `+`/`-`)](#arithmetic-operators----unary--)
  - [Rvalue `std::vector&&` Overloads](#rvalue-stdvector-overloads)
  - [Inner Product (`|`)](#inner-product-)
- [Ternary & Bounds (`fma`, `clamp`, `min`, `max`)](#ternary--bounds-fma-clamp-min-max)
- [Elementwise Math](#elementwise-math)
- [SIMD Implications](#simd-implications)
  - [Backends, Widths & Element Types](#backends-widths--element-types)
  - [SIMD Eligibility & Scalar Fallback](#simd-eligibility--scalar-fallback)
  - [Alignment, Tails & FMA](#alignment-tails--fma)
  - [Math Accuracy & Backend Differences](#math-accuracy--backend-differences)
  - [Macros & ODR Requirements](#macros--odr-requirements)

---

## Mental Model: Lazy AST vs. Eager Evaluation

Lvalue vector expressions are lazy. Arithmetic operators (`+`, `-`, `*`, `/`) and elementwise math functions build lightweight expression nodes (`UnaryExpr`, `BinExpr`, or `TernaryExpr`, all deriving from `ExprBase`). Nothing runs until an expression reaches a **sink**:

- Assignment: `assign`, `assign_into`, `assign_fixed_extent`, `assign_stream`, `assign_parallel`
- In-place operators: `<<=`, `+=`, `-=`, `*=`, `/=`
- Eager math helper: `sincos`
- Reductions: `sum`, `dot`, `norm_l2`, `norm_l2_squared`, `reduce_min`, `reduce_max`, `|`
- Explicit materialization: `expr.eval()` or `static_cast<std::vector<T>>(expr)`

Expression leaf operands use one of four forms (operands may also be nested expression nodes):

| Stored form | Source operand | Ownership |
|---|---|---|
| `VecRef<Vec>` | Lvalue contiguous vector (`std::vector`, `aligned_vector`, `std::span`, `std::array`) | Non-owning pointer + size |
| `StridedSpan<T>` | `StridedSpan` | Non-owning view copied by value (`data`, `size`, `stride`) |
| `ScalarVal<S>` | Scalar (`float`, `double`, integer, `std::complex`) | Owned scalar value |
| `OwnedVecLeaf<Vec>` | Rvalue `std::vector&&` used in mixed-type operations | Owns the moved `std::vector` buffer |

Expression nodes are `TriviallyCopyable` when their operands are, which lets them be captured by SYCL kernels.

### Lifetime Trap With `auto`

`auto expr = a + b;` stores raw pointers to `a` and `b`. It does not evaluate or own them.

```cpp
using namespace keisan::ops;

keisan::aligned_vector<double> a(4, 1.0), b(4, 3.0), out(4);

auto expr = a + b;   // lazy: holds raw pointers into a and b
a[0] = 99.0;         // expr is not evaluated yet
out <<= expr;        // out[0] == 102.0

// auto bad = a + std::array<double, 4>{1, 2, 3, 4}; // compile error: rvalue std::array overload is deleted
```

Rvalue `std::array` operands are rejected by deleted overloads because a `VecRef` into a temporary array would dangle immediately. Prefer writing the full expression directly in the sink call, or keep operands alive with named lvalues:

```cpp
std::array<double, 4> temp{1, 2, 3, 4};
out <<= a + temp; // safe: temp outlives the full expression
```

Rvalue `std::vector&&` operands are the exception; see [Rvalue `std::vector&&` Overloads](#rvalue-stdvector-overloads).

---

## Operands & Concepts

Public concepts live in `keisan` (see [`include/keisan/core/ops.hpp`](../../include/keisan/core/ops.hpp)):

| Concept | Accepts |
|---|---|
| `Scalar<T>` | Arithmetic types and `std::complex<R>`, excluding `bool` |
| `NumericVector<T>` | `std::vector`, `aligned_vector`, `std::span`, `std::array`, or `StridedSpan` with a `Scalar` `value_type` |
| `VectorExpression<T>` | `UnaryExpr`, `BinExpr`, `TernaryExpr` nodes |
| `VectorOperand<T>` | `NumericVector<T>` or `VectorExpression<T>` |
| `VectorContainerTarget<T>` | Mutable `std::vector<T, Alloc>&` or `std::array<T, N>&` |
| `VectorViewTarget<T>` | Mutable `std::span<T, Extent>` or `StridedSpan<T>` |

`std::complex<R>` is supported as a scalar and vector element type. `aligned_vector<T>` is a `std::vector` with a 64-byte-aligned allocator. `bool` is excluded from `Scalar` and all mutable vector targets.

---

## Assignment Sinks

### `assign`

```cpp
template<typename T, typename Alloc, VectorOperand Src>
inline void assign(std::vector<T, Alloc>& dst, const Src& src);

template<typename T, typename Alloc, VectorOperand Src>
inline void assign(std::vector<T, Alloc>& dst, const Src& src, WorkspaceArena& arena);

template<typename T, std::size_t Extent, VectorOperand Src>
    requires (!std::is_const_v<T>)
KEISAN_HOST_DEVICE_INLINE void assign(std::span<T, Extent> dst, const Src& src);

template<typename T, std::size_t Extent, VectorOperand Src>
    requires (!std::is_const_v<T>)
inline void assign(std::span<T, Extent> dst, const Src& src, WorkspaceArena& arena);

template<typename T, std::size_t N, VectorOperand Src>
KEISAN_HOST_DEVICE_INLINE void assign(std::array<T, N>& dst, const Src& src);

template<typename T, std::size_t N, VectorOperand Src>
inline void assign(std::array<T, N>& dst, const Src& src, WorkspaceArena& arena);

template<typename T, VectorOperand Src>
    requires (!std::is_const_v<T>)
KEISAN_HOST_DEVICE_INLINE void assign(StridedSpan<T> dst, const Src& src);

template<typename T, VectorOperand Src>
    requires (!std::is_const_v<T>)
inline void assign(StridedSpan<T> dst, const Src& src, WorkspaceArena& arena);
```

Evaluates `src` into `dst` in one fused loop. `std::array` supports both 2-argument `assign(dst, src)` and 3-argument `assign(dst, src, arena)` (as well as `dst <<= src`).

#### `std::vector` behavior

1. **Capacity check (always active):** If `dst.capacity() < src.size()`, throws `std::length_error` reporting `destination capacity <cap> < source size <req>; call dst.reserve(<req>) first` (or aborts under `KEISAN_NO_EXCEPTIONS`). `KEISAN_NO_CHECKS` does not disable this check.
2. **Resize order (aliasing safety):**
   - If `n < dst.size()`: evaluates `src` into `dst.data()` first, then calls `dst.resize(n)`. A source view into the old `dst` remains valid during evaluation.
   - If `n >= dst.size()`: calls `dst.resize(n)` first (no allocation because capacity is sufficient), then evaluates into `dst.data()`.
3. **No heap allocation on the hot path:** Requires `dst` pre-sized or pre-reserved with `reserve()`. The vector overload accepts an optional `WorkspaceArena&` for partial-overlap scratch.

```cpp
using namespace keisan::ops;

keisan::aligned_vector<double> u(1000, 2.0);
std::span<const double> half(u.data(), 500);

// Safe: evaluates half * 3.0 into u[0..499] BEFORE resizing u to 500.
keisan::assign(u, half * 3.0);

// Pre-reserve once, reuse with varying sizes:
keisan::aligned_vector<double> out;
out.reserve(1024);
keisan::assign(out, u + 1.0); // out.size() becomes 500, capacity() stays 1024
```

#### Span, array & `StridedSpan`

- `std::span` checks `dst.size() == src.size()` through `KEISAN_CHECK_SIZE_EQ` and calls `assign_fixed_extent<Extent>`. Disabled by `KEISAN_NO_CHECKS`, so mismatched sizes become caller responsibility/UB.
- `std::array` supports `assign(array, src)`, `assign(array, src, arena)`, and `array <<= src`, with the same size check.
- `StridedSpan` checks `dst.size() == src.size()`, delegates `stride == 1` to the contiguous fast path, and scatters non-unit strides. When SIMD eligibility holds, non-unit stride assignment evaluates SIMD chunks into a stack buffer and scatters lanes; see [Aliasing & Partial Overlap](#aliasing--partial-overlap).

---

### `assign_into` & `assign_fixed_extent`

```cpp
template<typename T, VectorOperand Src>
KEISAN_HOST_DEVICE_INLINE void assign_into(T* dst, std::size_t n, const Src& src);

template<typename T, VectorOperand Src>
KEISAN_HOST_DEVICE_INLINE void assign_into(T* dst, std::size_t n, const Src& src,
                                           std::span<T> scratch);

template<typename T, VectorOperand Src>
KEISAN_HOST_DEVICE_INLINE void assign_into(T* dst, std::size_t n, const Src& src,
                                           WorkspaceArena& arena);

template<std::size_t StaticExtent = std::dynamic_extent, typename T, VectorOperand Src>
KEISAN_HOST_DEVICE_INLINE void assign_fixed_extent(T* dst, std::size_t n, const Src& src);

template<std::size_t StaticExtent = std::dynamic_extent, typename T, VectorOperand Src>
KEISAN_HOST_DEVICE_INLINE void assign_fixed_extent(T* dst, std::size_t n, const Src& src,
                                                   std::span<T> scratch);

template<std::size_t StaticExtent = std::dynamic_extent, typename T, VectorOperand Src>
inline void assign_fixed_extent(T* dst, std::size_t n, const Src& src,
                                WorkspaceArena& arena);
```

Low-level runtime evaluation into a raw pointer. The pointer and `std::span<T> scratch` overloads are annotated `KEISAN_HOST_DEVICE_INLINE` and work inside SYCL device kernels. `WorkspaceArena` overloads are host-side (`assign_fixed_extent`'s arena overload is plain `inline`; `assign_into`'s arena wrapper delegates to it). These functions are **not `constexpr`**; arithmetic expression construction and reductions are compile-time capable, runtime assignment is not.

#### Preconditions

- `dst` is non-null and writable for at least `n` elements (unless `n == 0`).
- `n` must equal `src.size()`. With checks enabled, mismatch throws `std::invalid_argument` (or aborts under `KEISAN_NO_EXCEPTIONS`). `KEISAN_NO_CHECKS` disables `KEISAN_CHECK_SIZE_EQ`; a mismatch is then undefined behavior.
- `StaticExtent`: when passed explicitly (for example by `<<=` on `std::span<T, Extent>` or `std::array<T, N>`), the compiler can unroll fixed-size loops and eliminate dynamic bounds. Expressions derived from fixed-extent operands also propagate a static extent automatically.

#### Scratch overloads

Optional `std::span<T> scratch` or `WorkspaceArena& arena` buffers are used only for partial-overlap cases that exceed the built-in stack buffer. When the stack buffer is exceeded, a supplied scratch span that is too small for the overlap count triggers `std::invalid_argument`.

---

### Aliasing & Partial Overlap

Assignment classifies the source storage against the destination byte range:

| Relationship | Behavior |
|---|---|
| **No overlap** | Single pass directly into destination; `KEISAN_RESTRICT` may be used. |
| **Exact same-index aliasing** | Source and destination start at the same address, have the same element size, and matching stride (`stride == 1` for contiguous targets, or equal source/destination stride for `StridedSpan`). Single pass without a temporary buffer. |
| **Partial overlap** | Any other overlapping byte range: shifted destination (`dst + 1` from `src`), non-unit `StridedSpan` overlap, or differing source/destination element sizes. Evaluates into scratch first, then writes destination. |

Examples:

```cpp
using namespace keisan::ops;

keisan::aligned_vector<double> u(2048, 1.0);

// Exact alias: fused SIMD pass, no scratch
u <<= u * 2.0 + 1.0;

// Partial overlap: shifted by one element
std::span<const double> src(u.data(), 1025);
keisan::assign_into(u.data() + 1, 1025, src);
```

#### Partial-overlap scratch ladder

For an overlapping copy needing `n > stack capacity`:

1. Built-in stack buffer: `1024` elements on host, `128` on SYCL device.
2. Caller-supplied `std::span<T> scratch` or `WorkspaceArena` buffer, if provided and large enough.
3. Otherwise:
   - `KEISAN_STRICT_ZERO_MALLOC`: throws `std::bad_alloc` (or aborts under `KEISAN_NO_EXCEPTIONS`).
   - Host default: allocates a temporary `std::vector<T>(n)`.
   - SYCL device: triggers `KEISAN_DEVICE_ASSERT(false, ...)` (throws `std::invalid_argument` on host semantics, device assert/trap on device).

Caller-supplied scratch/arena overloads exist for `assign_into`, `assign_fixed_extent`, and `assign` (`std::vector`, `std::span`, `std::array`, `StridedSpan`). The `<<=` operator, compound operators, and `sincos` have no scratch/arena parameter and use only the stack/heap/error rungs.

`std::array` and `std::span` destination sizes are known, so a static-extent source may use compile-time unrolling. In all cases, keep destination and source sizes equal; disabling checks does not make mismatches safe.

---

### `assign_stream`

```cpp
template<typename T, typename Alloc, VectorOperand Src>
inline void assign_stream(std::vector<T, Alloc>& dst, const Src& src);

template<typename T, std::size_t Extent, VectorOperand Src>
    requires (!std::is_const_v<T>)
inline void assign_stream(std::span<T, Extent> dst, const Src& src);
```

Evaluates `src` into `dst` using **non-temporal streaming stores** (`_mm512_stream_*`, `_mm256_stream_*`, or `_mm_stream_*`) when compiled with x86 intrinsics and `T` is `float` or `double`. Other element types or non-x86 targets use the regular SIMD/scalar path.

#### Behavior

- `std::vector`: capacity check is always active (`std::length_error` reporting `destination capacity <cap> < source size <req>; call dst.reserve(<req>) first` if `dst.capacity() < src.size()`, independent of `KEISAN_NO_CHECKS`).
- `std::span`: size check uses `KEISAN_CHECK_SIZE_EQ` and can be disabled by `KEISAN_NO_CHECKS`.
- **Partial overlap falls back to `assign(dst, src)`.**
- **Exact aliasing** (`assign_stream(u, u + 1.0)`) does **not** fall back to `assign`; it uses the streaming path without `KEISAN_RESTRICT`, so destination and source are not promised to be disjoint. Prefer a separate output anyway, because streaming stores into lines you also read can serialize memory traffic.
- **Alignment peeling:** leading scalar writes align `p + i` to 64 bytes (AVX-512), 32 bytes (AVX), or 16 bytes (SSE2), then vector streaming stores run, followed by a scalar tail and `_mm_sfence()`. Destination need not be pre-aligned.

> **When not to use `assign_stream`:** Non-temporal stores bypass the CPU cache hierarchy and issue `_mm_sfence()`. If `dst` fits in cache, or you read `dst` shortly after writing it, this forces a cold RAM round-trip and is usually slower than `assign`. Reserve it for multi-megabyte, write-only outputs.

```cpp
using namespace keisan::ops;

constexpr std::size_t n = 1 << 22; // ~32 MB of doubles
keisan::aligned_vector<double> a(n, 1.0), b(n, 2.0), out(n);
keisan::assign_stream(out, a * 0.5 + b);
```

---

### `assign_parallel`

```cpp
template<typename T, typename Alloc, VectorOperand Src>
inline void assign_parallel(std::vector<T, Alloc>& dst, const Src& src);

template<typename T, std::size_t Extent, VectorOperand Src>
    requires (!std::is_const_v<T>)
inline void assign_parallel(std::span<T, Extent> dst, const Src& src);
```

Multi-threaded evaluation using OpenMP when `_OPENMP` is defined and the target is not SYCL device code.

#### Dispatch rules

1. **Capacity/size:**
   - `std::vector`: only checks `dst.capacity() < n` when `KEISAN_STRICT_ZERO_MALLOC` is defined (throwing `std::length_error` with `destination capacity <cap> < source size <req>; call dst.reserve(<req>) first`). Without that macro, `dst.resize(n)` may allocate if `dst` is too small.
   - `std::span`: checks size equality through `KEISAN_CHECK_SIZE_EQ`.
2. **Partial overlap** falls back to `assign(dst, src)`.
3. **Exact aliasing** keeps the parallel path, compiled without `KEISAN_RESTRICT`.
4. **Single-thread fallback** when any of:
   - `n < 131072` (avoids OpenMP fork/join overhead),
   - `_OPENMP` is not defined,
   - destination is SYCL device code,
   - `n > std::numeric_limits<std::int64_t>::max()` (falls back to `assign_into`).
5. **Parallel execution:** splits `[0, n)` into contiguous chunks across OpenMP threads inside a `KEISAN_NOINLINE` helper. Each thread runs `simd::SimdVec<T>` vector iterations when `simd::is_supported_v<T>` and `can_eval_simd_v<Storage, V>` hold, plus a scalar tail.

```cpp
using namespace keisan::ops;

keisan::aligned_vector<double> u(200'000, 1.0), f(200'000, 0.5), out;
// Default build: resize may allocate because out.capacity() < src.size().
// With KEISAN_STRICT_ZERO_MALLOC: throws std::length_error.
keisan::assign_parallel(out, keisan::sin(u) * keisan::exp(-f));
```

---

## Operators (`keisan::ops`)

All operator overloads live in `keisan::inline namespace ops`.

### Namespace & Overload Resolution

Because `std::vector`, `std::span`, and `std::array` are in `namespace std`, argument-dependent lookup (ADL) will not find `keisan::ops` when every operand is an STL container or scalar. Bring the operator namespace into scope:

```cpp
using namespace keisan::ops;

keisan::aligned_vector<double> a(1024, 1.0), b(1024, 2.0), out(1024);
keisan::assign(out, a + 0.5 * b);
```

Qualified `keisan::assign`, `keisan::sqrt`, `keisan::fma`, etc. work without the `using` directive, but any naked operators inside their arguments still need `keisan::ops` visible.

#### Troubleshooting operator lookup

- **No matching `operator+` / `*` / `<<=`:** Add `using namespace keisan::ops;` in the enclosing scope. Because `std::vector`, `std::array`, `std::span`, and scalars are not declared in `keisan`, ADL does not search `keisan::ops`.
- **`out = expr` fails to compile:** `std::vector::operator=` is a member function in `namespace std` and cannot accept a lazy `keisan` expression template. Use `keisan::assign(out, expr)` or `out <<= expr` instead.
- **Prefer no `using` directive?** Use qualified named calls (`keisan::assign`, `keisan::fma`, `keisan::dot`, `keisan::dot_conj`, `keisan::sqrt`), which work directly without importing `keisan::ops`.

---

### Assignment (`<<=`)

```cpp
dst <<= src;
```

Overloaded for mutable targets and `VectorOperand` sources:

| Target | Return | Behavior |
|---|---|---|
| `std::vector<T, Alloc>&` | `Lhs&` | Zero-malloc assignment; always checks `dst.capacity() >= src.size()`; resizes safely around evaluation. |
| `std::array<T, N>&` | `Lhs&` | Checks `N == src.size()` via `KEISAN_CHECK_SIZE_EQ`, then `assign_fixed_extent<N>`. |
| `std::span<T, Extent>` | `Lhs` by value | Checks `dst.size() == src.size()` via `KEISAN_CHECK_SIZE_EQ`, then `assign_fixed_extent<Extent>`. |
| `StridedSpan<T>` | `Lhs` by value | Checks `dst.size() == src.size()`, delegates stride 1 or scatters strided elements. |

Views are passed by value and returned by value, so `span <<= src` returns the same view descriptor. Container overloads return the destination reference.

---

### Compound Assignment (`+=`, `-=`, `*=`, `/=`)

`+=`, `-=`, `*=`, `/=` are overloaded for:

- `VectorContainerTarget` (`std::vector`, `std::array`) by `Lhs&`, returning `Lhs&`
- `VectorViewTarget` (`std::span`, `StridedSpan`) by value, returning `Lhs` by value

with either RHS form:

- a `VectorOperand` RHS (`dst += rhs`), or
- a `Scalar` RHS (`dst *= 2.0`).

#### Behavior & caveats

- All target element types must satisfy `is_valid_numeric_v<T>` (excludes `bool`).
- **Scalar RHS** overloads are `noexcept`; arithmetic follows native compound-assignment semantics (common type, then conversion back to `T` on store). They call `apply_scalar_inplace_ptr`, using `simd::SimdVec<T>` when the operation exists for the vector type and the scalar type is `T` or promotes to `T` (for example, integer `/=` falls back to scalar because integer SIMD has no division operator). When the scalar's common type differs from `T`, the scalar/pragma loop preserves the common-type result instead of narrowing the scalar before SIMD.
- **Vector RHS** overloads check size with `KEISAN_CHECK_SIZE_EQ` (disabled by `KEISAN_NO_CHECKS`) and classify overlap. Exact aliasing runs fused; partial overlap uses the stack/heap/error scratch rungs (compound operators have no scratch/arena parameter).
- **`StridedSpan`:** scalar compound assignment runs a scalar loop; vector compound assignment is also scalar and supports partial overlap via the stack/heap/error scratch ladder. It does not use SIMD vector chunks for strided compound updates.
- Fused expression RHS examples:

```cpp
using namespace keisan::ops;

u += 0.1 * rhs;   // RHS expression fused; no temporary vector
u *= 0.5;         // scalar path, noexcept
u += u * 0.25;    // exact alias is safe
```

---

### Arithmetic Operators (`+`, `-`, `*`, `/`, unary `+`/`-`)

- Unary `+arg`, `-arg` return `UnaryExpr<OpPos/OpNeg, ...>` (`constexpr`, `[[nodiscard]]`).
- Binary `lhs + rhs`, `lhs - rhs`, `lhs * rhs`, `lhs / rhs` are overloaded for:
  - `(VectorOperand, VectorOperand)`
  - `(VectorOperand, Scalar)`
  - `(Scalar, VectorOperand)`
- All return lazy `BinExpr` nodes (`constexpr`, `[[nodiscard]]`).
- Result element type is derived through `std::common_type` / the functor return type, so mixed element types are allowed in scalar expressions (for example `std::vector<float>` with a `double` scalar), but SIMD evaluation requires matching types for leaves (see [SIMD Eligibility & Scalar Fallback](#simd-eligibility--scalar-fallback)).
- The `std::array` rvalue operands are explicitly rejected by deleted overloads for unary and binary arithmetic, `fma`, `clamp`, `min`, `max`, `abs`, `conj`, and the `<cmath>`-style helpers.
- Binary and ternary constructors verify vector operand sizes equal at expression construction and throw `std::invalid_argument` (or abort under `KEISAN_NO_EXCEPTIONS`) on mismatch. This check is **not** disabled by `KEISAN_NO_CHECKS`.

```cpp
using namespace keisan::ops;

auto formula = (a + b) * 0.5 - c; // lazy AST, no loop
keisan::assign(out, formula);      // one fused loop
```

---

### Rvalue `std::vector&&` Overloads

`keisan::ops` provides dedicated overloads whenever at least one operand is an rvalue `std::vector<T, Alloc>&&` and `T` is valid numeric. Behavior depends on whether the result type stays `T`.

#### Same element type: eager in-place recycling

When `std::common_type_t<T, RhsValueType> == T` (and similarly for scalar RHS), the operation mutates the rvalue vector in place and returns `std::vector<T, Alloc>`:

| Form | Behavior |
|---|---|
| `-(std::vector&& v)` | Negates `v` in place and returns it (`noexcept`). |
| `+(std::vector&& v)` | Returns `std::move(v)` (`noexcept`). |
| `(std::vector&& lhs, const Rhs& rhs)` | `lhs += rhs`, `-=`, `*=`, `/=`, then returns `std::move(lhs)`. |
| `(const Lhs& lhs, std::vector&& rhs)` | Updates `rhs` in place with the correct operand order (for example `rhs[i] = lhs[i] - rhs[i]`, `rhs[i] = lhs[i] / rhs[i]`), returns `std::move(rhs)`. |
| `(std::vector&& lhs, std::vector&& rhs)` | Mutates `lhs` in place using `rhs`, returns `std::move(lhs)`. |
| `(std::vector&& v, Scalar s)` / `(Scalar s, std::vector&& v)` | Scalar compound update in place, returns `std::move(...)` (`noexcept`). |

#### Mixed element types: lazy AST with `OwnedVecLeaf`

When the common type differs from `T`—for example `std::vector<float>&& + double`, `std::vector<double>&& + std::complex<double>`, or `std::vector<float>&& + std::vector<double>&&`—the overload instead builds a lazy `BinExpr` whose moved vector operand is stored as an `OwnedVecLeaf`. The buffer ownership moves into the expression, so no extra allocation is made and the expression cannot dangle.

#### Subtle consequences

- Lvalue expressions are lazy; same-type rvalue `std::vector&&` operations are eager.
- `auto x = make_vec() + b;` has type `std::vector<double>` (eager), while `auto x = a + b;` has type `BinExpr<...>` (lazy).
- In `out <<= make_vec() + b * c;`, `b * c` is lazy, `make_vec() + (b * c)` eagerly evaluates into the temporary vector, and `<<=` copies it into `out`: two passes instead of one.
- Avoid moving a vector you still need: `std::move(a) + b` mutates/moves `a`.

```cpp
using namespace keisan::ops;

auto eager = make_vec(4) + b;             // returns std::vector<double>
auto lazy_mixed = std::vector<float>(4, 1.0f) + 2.0; // BinExpr storing OwnedVecLeaf<float>
keisan::assign(out, eager + lazy_mixed); // materializes into one output loop
```

---

### Inner Product (`|`)

Prefer the named calls `keisan::dot(lhs, rhs)` and `keisan::dot_conj(lhs, rhs)` as the primary API.

> **Warning — precedence & left conjugation:**
> - `operator|` conjugates its **left** operand for complex inputs (`dot_conj(lhs, rhs)`).
> - C++ bitwise-OR `|` has **lower** precedence than `+`, `-`, `*`, and `/`. Always parenthesize expressions mixing `|` with arithmetic (e.g., `(a + b) | c` or `(a | b) + 1.0`).

```cpp
template<VectorOperand Lhs, VectorOperand Rhs>
[[nodiscard]] constexpr auto operator|(const Lhs& lhs, const Rhs& rhs);
```

Equivalent to `keisan::dot_conj(lhs, rhs)` with the default `FAST` policy (for real operands this is the ordinary dot product; for complex operands it conjugates the left operand). It fuses expressions into the reduction loop with zero temporary allocation.

```cpp
using namespace keisan::ops;

double dot_real = keisan::dot(a, b);           // primary API
double dot_herm = keisan::dot_conj(a, b);      // explicit conjugate dot product
double fused    = (a + b) | c;                 // parenthesized: dot_conj(a + b, c)
double fixed    = (a | b) + 1.0;               // intended: dot_conj(a, b) + 1.0
double trap     = a | b + 1.0;                 // TRAP: parses as a | (b + 1.0), NOT dot_conj(a, b) + 1.0
```

---

## Ternary & Bounds (`fma`, `clamp`, `min`, `max`)

### `fma`

```cpp
template<typename A, typename B, typename C>
    requires (Scalar-or-VectorOperand for each, at least one VectorOperand)
[[nodiscard]] constexpr auto fma(A&& a, B&& b, C&& c);
```

Builds a lazy `TernaryExpr<OpFma, ...>` representing $a \cdot b + c$. Operands may independently be `VectorOperand` or `Scalar`; at least one must be a vector. Rvalue `std::array` operands are deleted.

- Scalar functor evaluation uses `std::fma(a, b, c)` at runtime (single rounding) and `a * b + c` when `std::is_constant_evaluated()` is true.
- Vector SIMD evaluation uses `simd::fma(va, vb, vc)`.
- Integral and complex scalar evaluation falls back to multiply-add (complex SIMD `fma` applies hardware FMA to the real-part multiply-add terms).

```cpp
keisan::assign(out, keisan::fma(a, b, -c)); // out = a * b - c
```

### `clamp`

```cpp
template<typename V, typename Lo, typename Hi>
    requires VectorOperand<V> &&
             (VectorOperand<Lo> || Scalar<Lo>) &&
             (VectorOperand<Hi> || Scalar<Hi>)
[[nodiscard]] constexpr auto clamp(const V& v, const Lo& lo, const Hi& hi);
```

Builds a lazy `TernaryExpr<OpClamp, ...>` computing `v < lo ? lo : (v > hi ? hi : v)`. `v` must be a `VectorOperand`; both bounds can independently be scalar or vector and are size-checked against `v` at construction. Non-NEON SIMD evaluation (including x86 and `std::simd`) uses `simd::select`; NEON uses `min(max(v, lo), hi)` built from its select-defined min/max.

### `min` / `max`

```cpp
[[nodiscard]] constexpr auto min(const Lhs& lhs, const Rhs& rhs); // (Vec, Vec), (Vec, Scalar), (Scalar, Vec)
[[nodiscard]] constexpr auto max(const Lhs& lhs, const Rhs& rhs); // (Vec, Vec), (Vec, Scalar), (Scalar, Vec)
```

Lazy `BinExpr` computing `l < r ? l : r` (`min`) and `l > r ? l : r` (`max`). Rvalue `std::array` operands are deleted.

---

## Elementwise Math

All helpers in [`include/keisan/core/math.hpp`](../../include/keisan/core/math.hpp) return lazy `UnaryExpr` / `BinExpr` / `TernaryExpr` nodes except `sincos`, which eagerly writes two outputs. Unary functions require a `VectorOperand`; binary functions take two vector operands or one vector and one `Scalar` operand. `std::array` rvalue overloads are deleted for every function below.

### Core arithmetic & complex helpers

| Function | Signature shape | `constexpr` | Notes |
|---|---|---|---|
| `abs(x)` | unary | Yes | `std::abs`/`simd::abs` for complex; `std::fabs`/SIMD `abs` for floats (bitwise sign mask during constant evaluation); unsigned-wrap negation for signed ints (avoids signed-overflow UB on `INT_MIN`); identity for unsigned ints. |
| `conj(x)` | unary | Yes | Complex conjugate; identity for non-complex scalars/vectors. |
| `real(x)`, `imag(x)` | unary | No | Extract real/imaginary entries; implemented via `std::real`/`std::imag` and SIMD complex helpers. |
| `arg(x)` | unary | No | Phase angle via `std::arg`/`simd::arg`; SIMD complex uses `atan2(im, re)` when available. |
| `mag2(x)` | unary | No | Elementwise squared magnitude (`std::norm` semantics, named `mag2` to avoid colliding with the vector `norm` reduction). |
| `fma(a, b, c)` | ternary, vector/scalar mix | Yes (construction) | See [`fma`](#fma). |
| `clamp(v, lo, hi)` | ternary | Yes (construction) | See [`clamp`](#clamp). |
| `min(l, r)`, `max(l, r)` | binary, vector/scalar mix | Yes (construction) | See [`min` / `max`](#min--max). |

### Scalar & vector math functions

Unary: `sqrt`, `exp`, `exp2`, `log`, `log2`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `expm1`, `log1p`, `erf`, `erfc`, `lgamma`, `tgamma`.

Binary with `(Vec, Vec)`, `(Vec, Scalar)`, and `(Scalar, Vec)` overloads: `atan2(y, x)`, `copysign(mag, sgn)`, `pow(base, exp)`.

All of these construct lazy nodes and are marked `inline`, not `constexpr`. Runtime behavior:

- Scalar evaluation calls the corresponding `std::` function through ADL (`std::sqrt`, `std::exp`, `std::sin`, `std::pow`, etc.).
- Vector evaluation can stay inside a fused SIMD loop when the backend provides the matching `simd::` function and the expression passes `can_eval_simd`; otherwise it runs the scalar loop with `KEISAN_PRAGMA_SIMD`.

```cpp
using namespace keisan::ops;

keisan::assign(out, keisan::sqrt(u * u + f * f));
keisan::assign(out, keisan::pow(keisan::abs(u), 1.5) + keisan::copysign(1.0, f));
```

### `sincos`

```cpp
template<VectorOperand Arg, typename SinDst, typename CosDst>
    requires (!is_rvalue_std_array<Arg>) &&
             (mutable container lvalue or view target for SinDst and CosDst)
inline void sincos(Arg&& arg, SinDst&& sin_out, CosDst&& cos_out);
```

Eager fused single-pass helper writing `sin(arg[i])` to `sin_out[i]` and `cos(arg[i])` to `cos_out[i]`. Both destination sizes are checked with `KEISAN_CHECK_SIZE_EQ` (disabled by `KEISAN_NO_CHECKS`), and an rvalue `std::array` source is deleted.

- Contiguous, disjoint, or exact in-place destinations take the fast path: zero scratch allocation, SIMD `sincos` when `SinT`, `CosT`, and `ArgT` are the same `float`/`double` type and `can_eval_simd` holds.
- `StridedSpan` output targets, partial input overlap, or overlapping outputs (`sin_out` and `cos_out` share memory) use the scratch ladder with a 1024-element host stack buffer (128 on SYCL) and heap/SYCL/error fallback.
- There is no `sincos` scratch/arena parameter overload; for large overlapping calls, avoid overlap or accept the default heap allocation (or the strict-zero-malloc error).

```cpp
using namespace keisan::ops;

constexpr std::size_t n = 1024;
std::vector<double> theta(n, 0.5), s(n), c(n);
keisan::sincos(theta, s, c); // one range reduction for both outputs
```

---

## SIMD Implications

SIMD is transparent in the API but affects performance, fallback behavior, and floating-point reproducibility. Backend implementations live under [`include/keisan/simd/`](../../include/keisan/simd/). See [docs/ksimd.md](../ksimd.md) for backend macros and setup flags.

### Backends, Widths & Element Types

`SimdTraits<T>` defaults to `is_supported = false`, `width = 1`. Supported types are:

- `float`, `double`
- `std::complex<float>`, `std::complex<double>` (stored as interleaved `re`/`im` SIMD vectors; width equals the real lane width)
- `int32_t`, `uint32_t`, `int64_t`, `uint64_t` (signed arithmetic wraps; bitwise/shift/compare operations available)
- `bool` is not supported. `float16_t` and `bfloat16_t` are storage/conversion helpers only, not operator/SIMD computation element types.

| Backend (compile-time selection) | `double` lanes | `float` lanes | 32-bit int lanes | 64-bit int lanes |
|---|---:|---:|---:|---:|
| AVX-512F | 8 | 16 | 16 | 8 |
| AVX (`__AVX__`) | 4 | 8 | 8 | 4 |
| SSE2 | 2 | 4 | 4 | 2 |
| ARM64 NEON | 2 | 4 | 4 | 2 |
| C++26 `std::simd` | `std::simd::vec<T>::size()` | `std::simd::vec<T>::size()` | `std::simd::vec<T>::size()` | `std::simd::vec<T>::size()` |
| Scalar fallback | unsupported traits (`width = 1`) | unsupported traits (`width = 1`) | unsupported traits (`width = 1`) | unsupported traits (`width = 1`) |

Backend precedence: `std::simd` (when available and not disabled) takes precedence over native intrinsics; otherwise AVX-512F, then AVX, then SSE2, then NEON, then scalar fallback. Backend selection is compile-time only; there is no runtime CPU dispatch.

### SIMD Eligibility & Scalar Fallback

For each assignment or compound-update loop, `can_eval_simd_v<Storage, SimdVec<T>>` requires:

1. `simd::is_supported_v<T>` is true for the destination element type.
2. Every vector leaf has exactly the destination SIMD element type (after removing cv-qualifiers).
3. Scalar leaves are arithmetic (excluding `bool`), plus complex scalars when the destination is complex SIMD.
4. Every expression node's functor is convertible to the SIMD vector type (for example, a SIMD operation exists for that type).

Consequences:

- **Mixed-type vector expressions are not SIMD.** `std::vector<float>` combined with `std::vector<double>`, or assigned into a `std::vector<double>` destination, uses the scalar/pragma loop. Keep vector leaf types uniform and matching the destination element type.
- **Scalar leaves are converted to the SIMD lane type.** On the SIMD path, scalar operands are cast to the destination element type before arithmetic; the scalar tail computes in the scalar expression type and casts only when storing. For example, a `double` scalar combined with `float` vectors is narrowed to `float` before SIMD arithmetic, and a floating scalar combined with integer vectors is truncated to integer before SIMD arithmetic. Either can differ from the scalar path.
- **Integer `/` is scalar.** Integer SIMD supports `+`, `-`, `*`, `min`/`max`, `abs`, `fma` (wrapping multiply-add), and bitwise ops, but not division; expressions containing integer division fall back to scalar evaluation.
- **Complex SIMD covers arithmetic and accessors.** `+`, `-`, `*`, `/` (Smith-scaled division), `conj`, `conj_mul`, `mag2`/`norm`, `abs`, `fma`, `real`, `imag`, and `arg` are supported where backend math allows; complex transcendental functions (`sqrt`, `exp`, `log`, trig, etc.) fall back to scalar per expression.
- **`StridedSpan` leaves are scalar.** `can_eval_simd` has no `StridedSpan` leaf specialization, so expressions reading a `StridedSpan` use the scalar/pragma loop. Assignment *into* a non-unit `StridedSpan` destination from a SIMD-eligible contiguous expression still evaluates SIMD chunks into a buffer and scatters lanes.
- **Aligned vs unaligned loads/stores** are selected at runtime via `simd::needs_alignment_dispatch` and `simd::is_aligned<alignof(V)>`. NEON-only and scalar builds have `needs_alignment_dispatch == false`; x86 and `std::simd` builds dispatch between aligned and unaligned variants when the source expression's alignment is known.
- **Scalar tails:** Contiguous `assign`/`assign_into`, `assign_parallel`, and compound loops process four vectors per iteration, then single vectors, then a scalar tail. `assign_stream` processes single vectors; strided assignment processes single SIMD chunks. Do not expect vector width to divide element counts.
- **Forcing scalar:** Define `KEISAN_NO_INTRINSICS` to disable native intrinsics and `std::simd`; define `KEISAN_NO_STD_SIMD` to disable only `std::simd` and fall back to native intrinsics/scalar. The scalar code path uses `KEISAN_PRAGMA_SIMD` where available.

### Alignment, Tails & FMA

- `aligned_vector<T>` and `aligned_allocator<T, 64>` give 64-byte alignment, but correctness never requires aligned input/output: `assign` and compound loops fall back to unaligned loads/stores.
- **FMA availability:** AVX-512F and NEON provide hardware FMA. AVX and SSE2 provide hardware FMA only when `__FMA__` is defined; otherwise `simd::fma(a, b, c)` is implemented as `a * b + c`, which performs **two roundings**.
- **Implicit contraction:** `BinExpr::eval_simd` contracts `a * b + c`, `a * b - c`, and `c - a * b` into `simd::fma` / `simd::fnma` / `simd::fms` when the backend provides those operations. This means a SIMD expression and the equivalent scalar expression (or a non-FMA build) can differ by round-off even though the source has the same formula. Use explicit `keisan::fma` when you want to document fused multiply-add intent, and still expect backend-dependent last-bit behavior unless the backend has FMA.
- `KEISAN_MATH_HAS_FMA` reports whether the SIMD math kernels can assume single-rounding hardware FMA. It is false under `KEISAN_NO_INTRINSICS`, SYCL device code, and whenever `KEISAN_HAS_STD_SIMD` is active; it is true for native AVX-512F, `__FMA__` x86, or NEON-only builds.

### Math Accuracy & Backend Differences

- `sqrt`, `abs`, `min`, `max`, `clamp`, and arithmetic map to native IEEE-754 hardware/SIMD operations where available.
- Transcendentals (`exp`, `log`, trig, `pow`, `erf`, `lgamma`, `tgamma`, etc.) use dedicated strict-IEEE SIMD math kernels on `float`/`double` SIMD backends. These are designed for IEEE-754 edge-case behavior (`NaN`, `±Inf`, `-0.0`, subnormals) but are **not guaranteed bit-identical to each other, to `std::` scalar libm, or across FMA/non-FMA builds**. Different backends and scalar fallback can differ by a few ULP and occasionally on edge cases; use ULP-tolerant comparisons in portable tests.
- When an expression contains any unsupported operation for SIMD (for example a complex transcendental or mixed-type leaf), the **whole sink loop** falls back to the scalar path, so it uses the scalar `std::` functions instead of the SIMD math kernels.
- `sincos` uses `OpSincos`; scalar fallback calls `std::sin` and `std::cos` separately, while SIMD computes both in one reduction/polynomial pass.

### Macros & ODR Requirements

Configuration macros change inline/template definitions in headers, including SIMD selection, checks, exception behavior, and allocation fallbacks:

| Macro | Effect relevant to `kcore` |
|---|---|
| `KEISAN_NO_INTRINSICS` | Disable native intrinsics and `std::simd`; use scalar fallback. |
| `KEISAN_NO_STD_SIMD` | Disable C++26 `std::simd`; keep native intrinsics/scalar. |
| `KEISAN_STRICT_ZERO_MALLOC` | Reject internal partial-overlap heap fallback with `std::bad_alloc`; makes `assign_parallel` reject vector capacity shortfalls instead of allocating. |
| `KEISAN_NO_EXCEPTIONS` | Replace throws with assertion diagnostic + `std::abort()` (or device trap). |
| `KEISAN_NO_CHECKS` | Disables `KEISAN_CHECK_SIZE_EQ` checks (sink/compound/`sincos` sizes, `assign_into` count), **not** `std::vector` capacity checks or binary/ternary expression construction checks. Mismatched sink sizes become UB. |

Every translation unit in the same linked program must use the same `KEISAN_*` macro configuration; mixing configurations violates the C++ ODR.
