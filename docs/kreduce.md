> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · **🟨 kreduce** · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · [Benchmarks](Benchmarks.md)

# 🟨 `kreduce` — Sums, Dots & Norms

Fast SIMD reductions (`sum`, `dot`, `norm`, `reduce_min`, `reduce_max`) with an option for **bit-identical** results across different CPUs and thread counts.

| Name | What it does |
|---|---|
| [`ReductionPolicy`](#reductionpolicy) | `FAST` (max speed) or `REPRODUCIBLE` (bit-identical) |
| [`sum` / `sum_reproducible` / `sum_parallel` / `sum_deterministic`](#sum) | Add up all elements |
| [`dot` / `dot_conj` / `dot_reproducible` / `dot_parallel` / `dot_deterministic`](#dot) | Dot product and conjugate dot product (`u \| v`) of two vectors |
| [`norm_l2` / `norm_l2_squared` / `norm_l1` / `norm_inf`](#norms) | $L_2$, squared $L_2$, $L_1$, and $L_\infty$ norms (also `norm_*_parallel`) |
| [`reduce_min` / `reduce_max`](#reduce_min--reduce_max) | Smallest / largest element |

---

## `ReductionPolicy`
```cpp
enum class ReductionPolicy { FAST, REPRODUCIBLE };
```
- `FAST` *(default)*: Fastest SIMD loop. Results can differ in the last bit between CPUs with different SIMD widths.
- `REPRODUCIBLE`: Adds numbers in a fixed deterministic tree order. `sum_parallel(x, ReductionPolicy::REPRODUCIBLE)` and `sum_reproducible(x)` produce **bit-identical** results for all `n` across thread counts on the same IEEE-754 architecture (also supported on `norm_l2`, `norm_l2_squared`, `norm_l1`, `dot_conj`, and `dot_parallel`).
- **Cross-CPU caveat**: Bit-identity assumes consistent IEEE-754 rounding without cross-ISA FMA contraction differences (`-ffp-contract=off` / `/fp:precise` if comparing across distinct CPU/FMA hardware) and does not apply to transcendental functions (`sin`, `exp`, etc.).

---

## `sum`
```cpp
sum(expr, policy = ReductionPolicy::FAST)
sum_reproducible(expr)
sum_parallel(expr)            // OpenMP multi-core (for n >= 131072)
sum_deterministic(expr)  // strict sequential scalar loop
```
Adds up all elements of `expr` (returns `0` if empty).

```cpp
using namespace keisan::ops;
double fast  = keisan::sum(u * f);
double exact = keisan::sum_reproducible(u * f);
double par   = keisan::sum_parallel(u * f);
```

---

## `dot`
```cpp
dot(a, b, policy = ReductionPolicy::FAST)
dot_reproducible(a, b)
dot_parallel(a, b)
dot_deterministic(a, b)
```
Computes $\sum_i a_i b_i$.

```cpp
double d_fast  = keisan::dot(x, y);
double d_repro = keisan::dot_reproducible(x, y);
double d_par   = keisan::dot_parallel(x, y);
```

<details>
<summary>Notes</summary>

- Throws `std::invalid_argument` if `a` and `b` have different sizes (unless `KEISAN_NO_CHECKS`).

</details>

---

## Norms
```cpp
norm_l2(expr)      // sqrt(sum(x^2))
norm_l2_squared(expr)   // sum(x^2)
norm_l1(expr)   // sum(|x|)
norm_inf(expr)  // max(|x|)
```
Vector norms that work on any vector or math expression.

```cpp
double l2   = keisan::norm_l2(u - u_exact);
double l2sq = keisan::norm_l2_squared(residual);
double l1   = keisan::norm_l1(flux);
double linf = keisan::norm_inf(error);
```

<details>
<summary>Notes</summary>

- `norm_l2()` scales internally to avoid overflow/underflow on very large or tiny numbers.
- `norm_inf()` always propagates `NaN` (never silently drops it).

</details>

---

## `reduce_min` / `reduce_max`
```cpp
reduce_min(expr)
reduce_max(expr)
```
Returns the smallest or largest value in `expr`. Throws `std::invalid_argument` if empty.

```cpp
double dt_min = keisan::reduce_min(wave_speeds);
double p_max  = keisan::reduce_max(pressure);
```
