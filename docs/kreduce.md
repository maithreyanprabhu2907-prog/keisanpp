> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · **🟨 kreduce** · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · [👁️ views](views.md) · [🕸️ sparse](sparse.md) · [Benchmarks](Benchmarks.md) · [Verification](Verification.md)

# 🟨 `kreduce` — Sums, Dots & Norms

Reductions over vectors, strided spans, and expressions, with an explicit accuracy policy.

| Name | What it does |
|---|---|
| [`ReductionPolicy`](#reductionpolicy) | `FAST`, `REPRODUCIBLE`, or `COMPENSATED` ordering |
| [`sum`](#sum) | Element sum and its reproducible/compensated/parallel variants |
| [`dot` / `dot_conj`](#dot) | Dot product, conjugate dot product (prefer over `u \| v`) |
| [Norms](#norms) | `norm_l2`, `norm_l2_squared`, `norm_l1`, `norm_inf` |
| [`reduce_min` / `reduce_max`](#reduce_min--reduce_max) | Extremal values, including NaN-safe handling |

---

## `ReductionPolicy`

`ReductionPolicy::FAST` uses the widest SIMD path. `REPRODUCIBLE` uses a blocked tree order that is bit-identical across thread counts. `COMPENSATED` uses Neumaier compensated summation. Parallel variants add `_parallel` to the function name; they select the parallel form of the same policy.

## `sum`

`sum(expr, policy)` accepts vectors, `StridedSpan`, `std::array`, and expressions. Named wrappers cover each policy: `sum_reproducible`, `sum_compensated`, `sum_deterministic`, and `sum_parallel`. An explicit accumulator type is available as `sum<AccT>(expr)`, so `sum<double>(float_vec)` accumulates in `double`.

## `dot`

`dot(lhs, rhs, policy)` and `dot_conj(lhs, rhs, policy)` return the real or complex dot product; prefer these named calls over the operator form `u | v`. `operator|` conjugates its left operand for complex inputs and has lower C++ precedence than `+`, `-`, `*`, `/` (always parenthesize, e.g. `(a | b) + c` or `(a + b) | c`). Wrappers: `dot_reproducible`, `dot_compensated`, `dot_deterministic`, `dot_parallel`. Mixed input types are promoted, and `dot<AccT>` selects the accumulator.

## Norms

- `norm_l2(expr)` and `norm_l2_squared(expr)` compute the Euclidean length and its square; `norm` is an alias for `norm_l2`.
- `norm_l1(expr)` sums absolute values.
- `norm_inf(expr)` returns the largest absolute value and is NaN-safe.
- Each accepts a `ReductionPolicy`, plus `_parallel` variants.

## `reduce_min` / `reduce_max`

`reduce_min(expr)` and `reduce_max(expr)` return the smallest and largest element. `reduce_max` is NaN-safe. Empty input is a precondition violation for both.

---

## Compensated & Higher-Precision Reductions

- **`ReductionPolicy::COMPENSATED`** (and `sum_compensated`, `dot_compensated`, `dot_conj_compensated`): Uses Neumaier compensated summation to preserve accuracy on ill-conditioned or `float` pipelines without heap allocation.
- **Explicit accumulator type (`AccT`)**: `sum<double>(x)`, `dot<double>(x, y)`, `norm_l1<double>(x)`, `norm_l2<double>(x)` accumulate `float` inputs in `double`.
- **`std::complex` & Extremal SIMD**: `std::complex<float>` and `std::complex<double>` expressions, `dot`, `dot_conj`, `norm_l1`, `norm_inf`, and `norm_l2_squared` use SIMD vectorization (with `vld2q`/`vst2q` on ARM64 NEON), and `reduce_min`, `reduce_max`, and `norm_inf` use 4x-unrolled SIMD reductions.
