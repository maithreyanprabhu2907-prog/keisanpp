
---

## Compensated & Higher-Precision Reductions

- **`ReductionPolicy::COMPENSATED`** (and `sum_compensated`, `dot_compensated`, `dot_conj_compensated`): Uses Neumaier compensated summation to preserve accuracy on ill-conditioned or `float` pipelines without heap allocation.
- **Explicit accumulator type (`AccT`)**: `sum<double>(x)`, `dot<double>(x, y)`, `norm_l1<double>(x)`, `norm_l2<double>(x)` accumulate `float` inputs in `double`.
- **`std::complex` & Extremal SIMD**: `std::complex<float>` and `std::complex<double>` expressions, `dot`, `dot_conj`, `norm_l1`, `norm_inf`, and `norm_l2_squared` use SIMD vectorization (with `vld2q`/`vst2q` on ARM64 NEON), and `reduce_min`, `reduce_max`, and `norm_inf` use 4x-unrolled SIMD reductions.
