# `keisan++` — Eye-Opening Curated Examples

> Every example below is verified against [`include/keisan/keisan.hpp`](../../include/keisan/keisan.hpp) and focuses on the **"trivial" details**—a 1-character shift, an `auto` keyword, a `reserve()` vs `resize()`, or an operator precedence rule—that silently change correctness, allocations, or performance.

---

## 1. `auto expr = a + b;` vs `auto vec = make_vec() + b;`
**The trivial detail:** `auto` on an lvalue expression captures a *non-owning view*, while `auto` on a same-type rvalue `std::vector` triggers *eager in-place mutation* and returns a `std::vector`. Mixed-type rvalue vectors build a lazy AST that owns the moved buffer.

```cpp
#include <keisan/keisan.hpp>
#include <array>

keisan::aligned_vector<double> make_vec(std::size_t n) {
    return keisan::aligned_vector<double>(n, 2.0);
}

int main() {
    using namespace keisan::ops;

    keisan::aligned_vector<double> a(4, 1.0), b(4, 3.0), out(4);

    // 1. Lvalue + Lvalue -> lazy BinExpr holding raw pointers (VecRef)
    auto expr = a + b; // type: BinExpr<OpAdd, VecRef<...>, VecRef<...>>
    a[0] = 99.0;       // expr has NOT been evaluated yet!
    out <<= expr;      // out[0] is 99.0 + 3.0 = 102.0

    // 2. Temporary std::array -> COMPILE ERROR (deleted overload)
    // A lazy expression would hold a pointer into the temporary and dangle.
    // auto bad = a + std::array<double, 4>{1, 2, 3, 4};

    // 3. Same-type rvalue std::vector&& -> EAGER in-place mutation, returns std::vector!
    auto eager = make_vec(4) + b; // type: aligned_vector<double>, NOT BinExpr
    // Also mutates `a` in-place if you write:
    auto moved = std::move(a) + b; // `a` is now moved-from and modified!

    // 4. Mixed-type rvalue std::vector&& -> lazy BinExpr owning the moved buffer
    auto mixed = std::vector<float>(4, 1.0f) + 2.0; // OwnedVecLeaf<float>, no extra malloc
}
```
**Takeaway:** Never store `auto expr = ...;` across statements unless every referenced operand outlives `expr`. Rvalue `std::array` operands are rejected at compile time.

---

## 2. `reserve(n)` vs `resize(n)` — Zero-Malloc Doesn't Mean Fixed-Size
**The trivial detail:** `assign` and `<<=` check `dst.capacity() >= src.size()`, **not** `dst.size() == src.size()`. And when shrinking, evaluation happens *before* `resize()`.

```cpp
#include <keisan/keisan.hpp>
#include <span>

int main() {
    using namespace keisan::ops;

    keisan::aligned_vector<double> src(500, 3.0);

    // Works with ZERO allocations even though dst.size() == 0:
    keisan::aligned_vector<double> dst;
    dst.reserve(1024);
    dst <<= src * 2.0; // dst.size() becomes 500; 0 heap allocations

    // Fails with std::length_error:
    // "keisan: operator<<=: destination capacity 0 < source size 500; call dst.reserve(500) first"
    // keisan::aligned_vector<double> empty;
    // empty <<= src;

    // Shrinking a vector from a slice of ITSELF is safe:
    keisan::aligned_vector<double> u(1000, 5.0);
    std::span<const double> first_half(u.data(), 500);
    u <<= first_half + 1.0; // evaluates u[0..499] BEFORE u.resize(500)
}
```
**Takeaway:** You can keep one pre-reserved buffer (`dst.reserve(max_n)`) and reuse it for varying sizes `n <= max_n` with `<<=` without ever triggering `malloc`.

---

## 3. A 1-Element Shift That Silently Allocates at `n = 1025`
**The trivial detail:** Exact aliasing (`u <<= u + 1`) runs in one fused SIMD pass. Shifting the destination by 1 element (`u[i + 1] = u[i]`) crosses `has_partial_overlap`, which uses a stack buffer up to `1024` elements—and **heap-allocates** at `1025` (or throws under `KEISAN_STRICT_ZERO_MALLOC`).

```cpp
#include <keisan/keisan.hpp>
#include <span>

int main() {
    using namespace keisan::ops;

    keisan::aligned_vector<double> u(2048, 1.0);

    // Case A: Exact same-index aliasing -> 1 fused SIMD loop, 0 extra memory
    u <<= u * 2.0 + 1.0;

    // Case B: Shifted by 1 element, n = 1024 -> fits in STACK_BUF_CAP (1024)
    keisan::assign_into(u.data() + 1, 1024, std::span<const double>(u.data(), 1024));

    // Case C: Shifted by 1 element, n = 1025 -> exceeds STACK_BUF_CAP!
    // Default build: silently heap-allocates std::vector<double>(1025).
    // With -DKEISAN_STRICT_ZERO_MALLOC: throws std::bad_alloc (or aborts).
    keisan::assign_into(u.data() + 1, 1025, std::span<const double>(u.data(), 1025));
}
```
*(On SYCL devices, `STACK_BUF_CAP` is `128` instead of `1024`, and exceeding it triggers `KEISAN_DEVICE_ASSERT`.)*

---

## 4. When `assign_stream` Hurts Speed (and When It Falls Back)
**The trivial detail:** Non-temporal streaming stores (`_mm256_stream_pd`) bypass CPU cache and emit `_mm_sfence()`. Three details matter:
1. Calling it on arrays that fit in L2/L3 cache (or arrays you read right after) is counterproductive.
2. **Partial overlap** falls back to `assign()`.
3. **Exact aliasing** (`assign_stream(u, u + 1.0)`) stays on the streaming path, compiled without `restrict`. It does not fall back, but reading and writing the same lines can serialize memory traffic.

```cpp
#include <keisan/keisan.hpp>
#include <span>

int main() {
    using namespace keisan::ops;

    // 1. Small array (fits in L1/L2): assign_stream is SLOWER than assign
    // because it forces a cold RAM write + sfence, then you immediately read it.
    keisan::aligned_vector<double> small_a(4096, 1.0), small_out(4096);
    keisan::assign_stream(small_out, small_a * 2.0); // anti-pattern!
    double s = keisan::sum(small_out);               // cache miss!

    // 2. Exact alias: still streams, no restrict. Prefer a separate output.
    keisan::aligned_vector<double> big(1 << 22, 1.0);
    keisan::assign_stream(big, big * 2.0); // streaming path, not a fallback

    // 3. Partial overlap: falls back to assign(), which needs overlap scratch.
    std::span<double> dst(big.data() + 1, big.size() - 1);
    std::span<const double> src(big.data(), big.size() - 1);
    keisan::assign_stream(dst, src * 2.0); // assign() + heap scratch above 1024
    (void)s;
}
```
**Takeaway:** Use `assign_stream(out, expr)` only when `out` is distinct from all inputs, multi-megabyte, and won't be read back immediately. Streaming native paths exist for x86 `float`/`double`; other types use the normal path.

---

## 5. `assign_parallel` Has Different Zero-Malloc Rules Than `assign`
**The trivial detail:** `assign` and `assign_stream` *always* throw `std::length_error` if `dst.capacity() < src.size()`. `assign_parallel` only checks `dst.capacity()` when `KEISAN_STRICT_ZERO_MALLOC` is defined—otherwise `dst.resize(n)` quietly allocates! Also, `assign_parallel` falls back to single-threaded `assign()` whenever `n < 131072` or when there is partial overlap; exact aliasing stays on the parallel path without `restrict`. Without OpenMP (or above `INT64_MAX` elements), it falls back to `assign_into()`.

```cpp
#include <keisan/keisan.hpp>

int main() {
    using namespace keisan::ops;

    keisan::aligned_vector<double> big_src(200'000, 1.0);
    keisan::aligned_vector<double> dst; // capacity() == 0

    // Default build: SUCCEEDS by allocating inside dst.resize(200'000)!
    // With -DKEISAN_STRICT_ZERO_MALLOC: throws std::length_error.
    keisan::assign_parallel(dst, big_src * 2.0);
}
```

---

## 6. `operator|` Precedence & Zero-Temp Fused Inner Products
**The trivial detail:** `u | v` is `keisan::dot_conj(u, v)` (for real vectors, the ordinary dot product; for complex vectors, the **left** operand is conjugated). Prefer `keisan::dot` / `keisan::dot_conj` for clarity: C++'s bitwise-OR `|` has **lower** precedence than `+`, `-`, `*`, `/`.

```cpp
#include <keisan/keisan.hpp>

int main() {
    using namespace keisan::ops;

    keisan::aligned_vector<double> a(1024, 1.0), b(1024, 2.0), c(1024, 3.0);

    // Preferred: named calls avoid precedence surprises and make conjugation explicit
    double d_plus_1 = keisan::dot_conj(a, b) + 1.0;
    double d_fused  = keisan::dot(a + b, c);

    // If using `|`, always parenthesize:
    double paren_lhs = (a | b) + 1.0;   // dot_conj(a, b) + 1.0
    double paren_sum = (a + b) | c;     // dot_conj(a + b, c)

    // Trap: `a | b + 1.0` parses as `a | (b + 1.0)` == dot_conj(a, b + 1.0), NOT dot_conj(a, b) + 1.0!
    double trap = a | b + 1.0;
}
```

---

## 7. `abs(INT_MIN)` and `constexpr` vs Runtime `fma`
**The trivial detail:**
- `keisan::abs` on signed integers computes `U{0} - static_cast<U>(x)` using unsigned arithmetic, avoiding C++ signed-overflow UB on `std::numeric_limits<int>::min()`.
- `keisan::fma` builds a `constexpr` expression, but scalar evaluation uses `a * b + c` (two roundings) during constant evaluation and `std::fma(a, b, c)` (single rounding) at runtime. SIMD uses backend `simd::fma`. Runtime sinks (`assign`, `assign_into`, `<<=`) are not `constexpr`.

```cpp
#include <keisan/keisan.hpp>
#include <array>
#include <limits>

inline constexpr std::array<double, 2> kA{1e16, 1.0};
inline constexpr std::array<double, 2> kB{1.0, 2.0};
inline constexpr std::array<double, 2> kC{-1e16, 3.0};

// Compile-time expression evaluation: scalar fma uses a*b+c and indexing is constexpr.
constexpr auto ct_fma = keisan::fma(kA, kB, kC);
static_assert(ct_fma[0] == (kA[0] * kB[0] + kC[0]));

int main() {
    using namespace keisan::ops;

    // Safe even for INT_MIN (no signed overflow UB)
    std::array<int, 2> ints{std::numeric_limits<int>::min(), -42};
    std::array<int, 2> abs_ints{};
    abs_ints <<= keisan::abs(ints);

    // Runtime assign_into evaluates scalar OpFma with std::fma (single rounding).
    std::array<double, 2> out{};
    keisan::assign_into(out.data(), 2, ct_fma);
    (void)abs_ints;
    (void)out;
}
```
