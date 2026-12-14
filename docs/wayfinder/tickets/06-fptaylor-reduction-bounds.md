# Define FPTaylor & MPFR Target Bounds for `FAST` / `COMPENSATED`

**Label:** `wayfinder:research` (AFK)  
**Part of:** [formal-assurance-map.md](../formal-assurance-map.md)  
**Blocked by:** None (unblocked by [01-pin-release-matrix.md](01-pin-release-matrix.md))  
**Status:** Resolved

## Question

Determine concrete, mathematically justified ULP / relative-error bounds for `kreduce` `FAST` and `COMPENSATED` (`NeumaierAcc`) paths and `OpFma` (including unfused `a * b + c` fallback on scalar/non-FMA SSE2/AVX2) under the pinned IEEE-754 and contraction policy from ticket `01`.

## Resolution

Assuming IEEE-754 round-to-nearest-even (`u = 2^-24` for `float`, `u = 2^-53` for `double`), `-fno-fast-math -ffp-contract=off`, no FTZ/DAZ, and no overflow/underflow (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM: <https://epubs.siam.org/doi/book/10.1137/1.9780898718027>):

1. **`kreduce::FAST` (`include/keisan/kreduce.hpp:522-594`):**
   - *SIMD path (4 accumulators of width `W` + balanced tree merge + up to `W - 1` tail):* effective depth `d <= ceil(N / (4W)) + log2(4W) + (W - 1)` (`<= N - 1` for `N >= 1`).
   - *Scalar path (8 accumulators + depth-3 tree + up to 7 tail):* `d <= ceil(N / 8) + 10` (`<= N - 1` for `N >= 1`).
   - *Target bound:* `|fl(S_fast) - S| <= gamma_d * sum |x_i|` where `gamma_d = (d * u) / (1 - d * u)` (`d * u < 1`), i.e., relative forward error `<= gamma_d * cond(S)` with `cond(S) = (sum |x_i|) / |sum x_i|`.
2. **`kreduce::COMPENSATED` (`NeumaierAcc`, `include/keisan/kreduce.hpp:454-503`):**
   - *Sequential (`neumaier_reduce_range`):* For `N * u < 0.1`, `|fl(S_neumaier) - S| <= (2u + O(N * u^2)) * sum |x_i|`, i.e., relative forward error `<= (2u + O(N * u^2)) * cond(S)`.
   - *Parallel OpenMP (`NeumaierAcc::merge`, `:495-498`):* Merging `P <= 128` thread accumulators adds `<= P` compensation steps, preserving `O(u)` leading error: `(2u + O((N + P) * u^2)) * sum |x_i|`.
3. **`OpFma` (`include/keisan/kcore.hpp:450-469`) & Unfused Fallback (`include/keisan/ksimd.hpp:1382-1384`):**
   - *Hardware/libm FMA (`std::fma` or AVX2/AVX-512/NEON FMA):* Single rounding, `|fl(fma(a,b,c)) - (a*b+c)| <= u * |a*b+c|` (`<= 0.5 ulp`).
   - *Unfused fallback (`a * b + c` on scalar fallback, `constexpr`, and non-`__FMA__` SSE2/AVX2):* Double rounding, forward **absolute** error `<= u * (|a * b| + |a * b + c|) + O(u^2)`. Under catastrophic cancellation (`a * b ≈ -c`), relative error is **unbounded**. Public specs must **not** claim uniform `0.5 ulp` for `OpFma` across non-FMA backends.
4. **FPTaylor & MPFR Oracle:**
   - Use **FPTaylor** (<https://github.com/soarlab/FPTaylor>; Solovyev et al., *ACM TOPLAS* 2018, <https://dl.acm.org/doi/10.1145/3230733>) for fixed-size kernel bounds (`OpFma`, `NeumaierAcc::add` step, small-`N` reductions) combined with Higham/Neumaier inductive bounds for unbounded `N`.
   - Use **256-bit MPFR** (<https://www.mpfr.org/>, `u_oracle = 2^-256`, LGPL-3.0+ dev/CI only; minimum 128-bit) as the differential oracle for `binary64`.
