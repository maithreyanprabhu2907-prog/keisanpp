> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · **🟪 ksimd** · [Benchmarks](Benchmarks.md)

# 🟪 `ksimd` — Concepts & Macros

C++20 concepts for writing generic functions, plus compile-time switches for strict zero-malloc, no-exceptions, or scalar-only builds.

| Name | Kind | What it does |
|---|---|---|
| [`Scalar`](#concepts) | Concept | `float`, `double`, integers, or `std::complex` |
| [`NumericVector`](#concepts) | Concept | `vector`, `aligned_vector`, `span`, `array`, or `StridedSpan` |
| [`VectorExpression` / `VectorOperand`](#concepts) | Concepts | Math expressions and valid vector inputs |
| [`SyclCompatible` / `real_of_t`](#SyclCompatible--real_of_t) | Trait / Concept | SYCL GPU kernel check & underlying real type |
| [`KEISAN_*`](#compile-time-macros) | Macros | Build flags (`NO_INTRINSICS`, `STRICT_ZERO_MALLOC`, `NO_EXCEPTIONS`, `NO_CHECKS`) |

---

## Concepts
```cpp
template<typename T> concept Scalar;
template<typename T> concept NumericVector;
template<typename T> concept VectorExpression;
template<typename T> concept VectorOperand; // NumericVector<T> || VectorExpression<T>
```
Use `VectorOperand` when writing your own helper that accepts both vectors and lazy math expressions.

```cpp
template<keisan::VectorOperand Expr>
auto l2_energy(const Expr& e) {
    return 0.5 * keisan::norm_l2_squared(e);
}
```

---

## `SyclCompatible` / `real_of_t`
```cpp
template<typename T> concept SyclCompatible;
template<typename T> inline constexpr bool is_sycl_compatible_v;
template<typename T> using real_of_t = ...;
```
- `SyclCompatible<T>`: True if `T` is trivially copyable (safe to pass by value to a SYCL GPU kernel).
- `real_of_t<T>`: Extracts `double` from `std::complex<double>` (or returns `T` unchanged).

```cpp
static_assert(keisan::is_sycl_compatible_v<keisan::StridedSpan<double>>);
static_assert(std::same_as<keisan::real_of_t<std::complex<double>>, double>);
```

---

## Compile-Time Macros

Define these **before** `#include <keisan/keisan.hpp>` (or pass `-D...` to your compiler):

| Macro | What it does |
|---|---|
| `KEISAN_NO_INTRINSICS` | Turns off `<simd>` and x86 intrinsics; runs plain portable scalar loops. |
| `KEISAN_STRICT_ZERO_MALLOC` | Errors instead of allocating if `assign_parallel` needs more capacity or a stack alias buffer overflows. |
| `KEISAN_NO_EXCEPTIONS` | Replaces `throw` with `assert` + `std::abort()` (for `-fno-exceptions` builds). |
| `KEISAN_NO_CHECKS` | Skips runtime size-mismatch checks in hot paths. |
