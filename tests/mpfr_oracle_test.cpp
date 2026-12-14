#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

#include <mpfr.h>

#include "keisan/keisan.hpp"

namespace {

constexpr mpfr_prec_t kOraclePrec = 256;

struct MpfrVal {
    mpfr_t v;
    MpfrVal() { mpfr_init2(v, kOraclePrec); }
    ~MpfrVal() { mpfr_clear(v); }
    MpfrVal(const MpfrVal&) = delete;
    MpfrVal& operator=(const MpfrVal&) = delete;
};

double mpfr_sum_abs(const std::vector<double>& xs, MpfrVal& out_sum, MpfrVal& out_abs_sum) {
    mpfr_set_d(out_sum.v, 0.0, MPFR_RNDN);
    mpfr_set_d(out_abs_sum.v, 0.0, MPFR_RNDN);
    MpfrVal tmp, abs_tmp;
    for (double x : xs) {
        mpfr_set_d(tmp.v, x, MPFR_RNDN);
        mpfr_add(out_sum.v, out_sum.v, tmp.v, MPFR_RNDN);
        mpfr_abs(abs_tmp.v, tmp.v, MPFR_RNDN);
        mpfr_add(out_abs_sum.v, out_abs_sum.v, abs_tmp.v, MPFR_RNDN);
    }
    return mpfr_get_d(out_sum.v, MPFR_RNDN);
}

double mpfr_abs_diff_d(double computed, const MpfrVal& exact) {
    MpfrVal c, diff;
    mpfr_set_d(c.v, computed, MPFR_RNDN);
    mpfr_sub(diff.v, c.v, exact.v, MPFR_RNDN);
    mpfr_abs(diff.v, diff.v, MPFR_RNDN);
    return mpfr_get_d(diff.v, MPFR_RNDU);
}

void check_reduction_bounds(const std::vector<double>& xs, const char* label) {
    const double u = std::ldexp(1.0, -53); // binary64 unit roundoff 2^-53
    const std::size_t n = xs.size();
    if (n == 0) return;

    MpfrVal exact_sum, exact_abs;
    (void)mpfr_sum_abs(xs, exact_sum, exact_abs);
    const double sum_abs_d = mpfr_get_d(exact_abs.v, MPFR_RNDU);

    const double fast_val = keisan::sum(xs);
    const double comp_val = keisan::sum_compensated(xs);
    const double repr_seq = keisan::sum_reproducible(xs);
    const double repr_par = keisan::sum_parallel(xs, keisan::ReductionPolicy::REPRODUCIBLE);

    // 1. REPRODUCIBLE sequential == parallel bitwise identity
    if (std::bit_cast<std::uint64_t>(repr_seq) != std::bit_cast<std::uint64_t>(repr_par)) {
        std::fprintf(stderr, "FAIL (%s): REPRODUCIBLE seq != par bitwise\n", label);
        std::abort();
    }

    // 2. FAST bound: |fl(S) - S| <= gamma_{n-1} * sum |x_i|
    const double d = static_cast<double>(n - 1);
    const double gamma_d = (d * u) / (1.0 - d * u);
    const double fast_err = mpfr_abs_diff_d(fast_val, exact_sum);
    if (fast_err > gamma_d * sum_abs_d * (1.0 + 1e-12)) {
        std::fprintf(stderr, "FAIL (%s): FAST error %.3e exceeds bound %.3e\n",
                     label, fast_err, gamma_d * sum_abs_d);
        std::abort();
    }

    // 3. COMPENSATED (NeumaierAcc) bound: |fl(S) - S| <= (2u + O(N*u^2)) * sum |x_i|
    //    Conservative check: (2u + 8 * n * u * u) * sum |x_i|
    const double comp_bound = (2.0 * u + 8.0 * static_cast<double>(n) * u * u) * sum_abs_d;
    const double comp_err = mpfr_abs_diff_d(comp_val, exact_sum);
    if (comp_err > comp_bound * (1.0 + 1e-12)) {
        std::fprintf(stderr, "FAIL (%s): COMPENSATED error %.3e exceeds bound %.3e\n",
                     label, comp_err, comp_bound);
        std::abort();
    }
}

void check_op_fma() {
    const double u = std::ldexp(1.0, -53);
    std::vector<double> a = {1.0 + 1e-8, 1e16, -1e16, 1.2345678901234567};
    std::vector<double> b = {1.0 - 1e-8, 1.0,  1.0,   0.9876543210987654};
    std::vector<double> c = {-1.0,       1.0,  1.0,   -1.2193263113702179};

    std::vector<double> out(a.size(), 0.0);
    keisan::assign(out, keisan::fma(a, b, c));

    MpfrVal ma, mb, mc, prod, exact;
    for (std::size_t i = 0; i < a.size(); ++i) {
        mpfr_set_d(ma.v, a[i], MPFR_RNDN);
        mpfr_set_d(mb.v, b[i], MPFR_RNDN);
        mpfr_set_d(mc.v, c[i], MPFR_RNDN);
        mpfr_fma(exact.v, ma.v, mb.v, mc.v, MPFR_RNDN);
        const double err = mpfr_abs_diff_d(out[i], exact);

        // Ticket 06 split bound: unfused fallback allows u * (|ab| + |ab+c|) + 8*u^2*|ab|
        const double abs_ab = std::abs(a[i] * b[i]);
        const double abs_exact = std::abs(mpfr_get_d(exact.v, MPFR_RNDU));
        const double unfused_bound = u * (abs_ab + abs_exact) + 8.0 * u * u * abs_ab + 1e-300;
        if (err > unfused_bound) {
            std::fprintf(stderr, "FAIL (OpFma[%zu]): err %.3e > unfused bound %.3e\n",
                         i, err, unfused_bound);
            std::abort();
        }
    }
}

} // namespace

int main() {
    std::mt19937_64 rng(20261214ULL);
    std::uniform_real_distribution<double> dist(-1e3, 1e3);

    // 1. Random moderate-size vector
    std::vector<double> v1(2048);
    for (double& x : v1) x = dist(rng);
    check_reduction_bounds(v1, "random_2048");

    // 2. Ill-conditioned cancellation test (Neumaier stress: 1000 small terms between +/-1e15)
    std::vector<double> v2;
    v2.reserve(1002);
    v2.push_back(1e15);
    for (int i = 0; i < 1000; ++i) v2.push_back(0.1);
    v2.push_back(-1e15);
    check_reduction_bounds(v2, "ill_conditioned");

    // 3. Large parallel OpenMP threshold (>= 131072)
    std::vector<double> v3(140000);
    for (std::size_t i = 0; i < v3.size(); ++i) {
        v3[i] = (i % 2 == 0 ? 1.0 : -1.0) * (1.0 + static_cast<double>(i % 17) * 1e-4);
    }
    check_reduction_bounds(v3, "parallel_140k");

    // 4. OpFma vs 256-bit MPFR
    check_op_fma();

    std::printf("PASS: 256-bit MPFR differential oracle verified all reduction and OpFma bounds.\n");
    return 0;
}
