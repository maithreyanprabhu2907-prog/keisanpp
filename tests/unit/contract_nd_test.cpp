#include <gtest/gtest.h>
#include "support/contract.hpp"
#include "support/zero_malloc.hpp"

#include <keisan/tensor/contract_nd.hpp>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

template<typename T>
void expect_near_scalar(T actual, T expected, double tol, const char* label = "") {
    if constexpr (std::is_same_v<T, std::complex<float>> ||
                  std::is_same_v<T, std::complex<double>>) {
        EXPECT_NEAR(std::real(actual), std::real(expected), tol) << label << " (real)";
        EXPECT_NEAR(std::imag(actual), std::imag(expected), tol) << label << " (imag)";
    } else {
        EXPECT_NEAR(static_cast<double>(actual), static_cast<double>(expected), tol) << label;
    }
}

template<typename T>
T maybe_conj_ref(T v, bool do_conj) {
    if constexpr (std::is_same_v<T, std::complex<float>> ||
                  std::is_same_v<T, std::complex<double>>) {
        return do_conj ? std::conj(v) : v;
    } else {
        (void)do_conj;
        return v;
    }
}

// Simple deterministic reference contraction (supports arbitrary rank, strides,
// negative strides, conjugation, and aliasing by writing into a separate buffer).
template<typename T>
std::vector<T> reference_contract_nd(
    const T* a_data,
    std::span<const std::size_t> shape_a,
    std::span<const std::ptrdiff_t> strides_a,
    const T* b_data,
    std::span<const std::size_t> shape_b,
    std::span<const std::ptrdiff_t> strides_b,
    const T* c_init,
    std::span<const std::size_t> shape_c,
    std::span<const std::ptrdiff_t> strides_c,
    std::span<const std::size_t> axes_a,
    std::span<const std::size_t> axes_b,
    T alpha,
    T beta,
    bool conj_a = false,
    bool conj_b = false
) {
    std::vector<std::size_t> free_a, free_b;
    for (std::size_t d = 0; d < shape_a.size(); ++d) {
        bool is_c = false;
        for (std::size_t ax : axes_a) {
            if (ax == d) { is_c = true; break; }
        }
        if (!is_c) free_a.push_back(d);
    }
    for (std::size_t d = 0; d < shape_b.size(); ++d) {
        bool is_c = false;
        for (std::size_t ax : axes_b) {
            if (ax == d) { is_c = true; break; }
        }
        if (!is_c) free_b.push_back(d);
    }
    std::size_t m = 1, n = 1, k = 1;
    for (std::size_t ax : free_a) m *= shape_a[ax];
    for (std::size_t ax : free_b) n *= shape_b[ax];
    for (std::size_t ax : axes_a) k *= shape_a[ax];

    std::vector<T> out(m * n, T{0});
    for (std::size_t mi = 0; mi < m; ++mi) {
        std::size_t tm = mi;
        std::ptrdiff_t oa = 0, oc_base = 0;
        for (std::size_t ri = free_a.size(); ri > 0; --ri) {
            const std::size_t idx = ri - 1;
            const std::size_t ax = free_a[idx];
            const std::size_t coord = tm % shape_a[ax];
            tm /= shape_a[ax];
            oa += static_cast<std::ptrdiff_t>(coord) * strides_a[ax];
            oc_base += static_cast<std::ptrdiff_t>(coord) * strides_c[idx];
        }
        for (std::size_t ni = 0; ni < n; ++ni) {
            std::size_t tn = ni;
            std::ptrdiff_t ob = 0, oc = oc_base;
            for (std::size_t ri = free_b.size(); ri > 0; --ri) {
                const std::size_t idx = ri - 1;
                const std::size_t ax = free_b[idx];
                const std::size_t coord = tn % shape_b[ax];
                tn /= shape_b[ax];
                ob += static_cast<std::ptrdiff_t>(coord) * strides_b[ax];
                oc += static_cast<std::ptrdiff_t>(coord) * strides_c[free_a.size() + idx];
            }
            T acc{0};
            for (std::size_t ki = 0; ki < k; ++ki) {
                std::size_t tk = ki;
                std::ptrdiff_t oka = 0, okb = 0;
                for (std::size_t ri = axes_a.size(); ri > 0; --ri) {
                    const std::size_t idx = ri - 1;
                    const std::size_t aa = axes_a[idx];
                    const std::size_t ab = axes_b[idx];
                    const std::size_t coord = tk % shape_a[aa];
                    tk /= shape_a[aa];
                    oka += static_cast<std::ptrdiff_t>(coord) * strides_a[aa];
                    okb += static_cast<std::ptrdiff_t>(coord) * strides_b[ab];
                }
                acc += maybe_conj_ref(a_data[oa + oka], conj_a) *
                       maybe_conj_ref(b_data[ob + okb], conj_b);
            }
            out[mi * n + ni] = (beta == T{0}) ? (alpha * acc) : (alpha * acc + beta * c_init[oc]);
        }
    }
    (void)shape_c;
    return out;
}

TEST(ContractNdLeafChecks, AxisCoalescingAndOverflow) {
    KEISAN_CONTRACT("tensor.contract_nd.reference");
    using namespace keisan::detail;
    constexpr std::size_t kMaxSz = std::numeric_limits<std::size_t>::max();
    constexpr std::ptrdiff_t kMaxPd = std::numeric_limits<std::ptrdiff_t>::max();
    constexpr std::ptrdiff_t kMinPd = std::numeric_limits<std::ptrdiff_t>::min();

    // Positive contiguous.
    auto p = cnd_try_coalesce_pair(4, 6, 3, 2);
    EXPECT_TRUE(p.can_merge);
    EXPECT_EQ(p.merged_extent, 12u);
    EXPECT_EQ(p.merged_stride, 2);

    // Negative contiguous.
    p = cnd_try_coalesce_pair(5, -12, 4, -3);
    EXPECT_TRUE(p.can_merge);
    EXPECT_EQ(p.merged_extent, 20u);
    EXPECT_EQ(p.merged_stride, -3);

    // Broadcast (zero stride).
    p = cnd_try_coalesce_pair(5, 0, 7, 0);
    EXPECT_TRUE(p.can_merge);
    EXPECT_EQ(p.merged_extent, 35u);
    EXPECT_EQ(p.merged_stride, 0);

    // Zero / unit axes.
    p = cnd_try_coalesce_pair(0, 999, 4, 1);
    EXPECT_TRUE(p.can_merge);
    EXPECT_EQ(p.merged_extent, 0u);
    EXPECT_EQ(p.merged_stride, 0);

    p = cnd_try_coalesce_pair(1, -999, 7, 3);
    EXPECT_TRUE(p.can_merge);
    EXPECT_EQ(p.merged_extent, 7u);
    EXPECT_EQ(p.merged_stride, 3);

    p = cnd_try_coalesce_pair(7, 5, 1, -999);
    EXPECT_TRUE(p.can_merge);
    EXPECT_EQ(p.merged_extent, 7u);
    EXPECT_EQ(p.merged_stride, 5);

    // Non-coalesceable mismatches.
    EXPECT_FALSE(cnd_try_coalesce_pair(4, 7, 3, 2).can_merge);
    EXPECT_FALSE(cnd_try_coalesce_pair(4, -6, 3, 2).can_merge);

    // Signed & unsigned overflow guards.
    EXPECT_FALSE(cnd_try_coalesce_pair(kMaxSz, 1, 2, 1).can_merge);
    EXPECT_FALSE(cnd_try_coalesce_pair(2, kMaxPd, 2, kMaxPd).can_merge);
    EXPECT_FALSE(cnd_try_coalesce_pair(2, kMinPd, 2, kMinPd).can_merge);

    std::ptrdiff_t prod = 0;
    EXPECT_FALSE(cnd_checked_mul_ptrdiff(kMinPd, -1, prod));
    EXPECT_FALSE(cnd_checked_mul_ptrdiff(-1, kMinPd, prod));
    EXPECT_FALSE(cnd_checked_mul_ptrdiff(kMinPd, 2, prod));
    EXPECT_TRUE(cnd_checked_mul_ptrdiff(kMinPd, 1, prod));
    EXPECT_EQ(prod, kMinPd);

    std::ptrdiff_t sum = 0;
    EXPECT_FALSE(cnd_checked_add_ptrdiff(kMaxPd, 1, sum));
    EXPECT_FALSE(cnd_checked_add_ptrdiff(kMinPd, -1, sum));
    EXPECT_TRUE(cnd_checked_add_ptrdiff(kMaxPd, -5, sum));
    EXPECT_EQ(sum, kMaxPd - 5);

    // Multi-axis coalescing skips unit axes and merges contiguous triples.
    std::array<std::size_t, 5> shape{2, 1, 3, 4, 2};
    std::array<std::ptrdiff_t, 5> strides{24, 999, 8, 2, 1};
    std::array<std::size_t, 5> axes{0, 1, 2, 3, 4};
    std::array<ContractNdAxisGroup, 8> groups{};
    std::size_t ng = 0, total = 0;
    EXPECT_EQ(cnd_coalesce_axes(shape.data(), shape.size(), strides.data(),
                                axes.data(), axes.size(),
                                groups.data(), groups.size(), ng, total),
              ContractNdCheckStatus::ok);
    EXPECT_EQ(ng, 1u);
    EXPECT_EQ(total, 48u);
    EXPECT_EQ(groups[0].extent, 48u);
    EXPECT_EQ(groups[0].stride, 1);

    // Dual-operand coalescing rejects when only one operand is contiguous.
    auto pd_ok = cnd_try_coalesce_pair_dual(3, 8, -4, 2, 4, -2);
    EXPECT_TRUE(pd_ok.can_merge);
    EXPECT_EQ(pd_ok.merged_extent, 6u);
    EXPECT_EQ(pd_ok.merged_stride_a, 4);
    EXPECT_EQ(pd_ok.merged_stride_b, -2);
    EXPECT_FALSE(cnd_try_coalesce_pair_dual(3, 8, 5, 2, 4, 2).can_merge);
}

TEST(ContractNdLeafChecks, MatrixClassificationAndConjTransMapping) {
    KEISAN_CONTRACT("tensor.contract_nd.reference");
    using namespace keisan::detail;

    // Row-major NoTrans (padded leading dim).
    auto lay = cnd_classify_matrix_operand(4, 3, 1, 10, 1, 1, true);
    EXPECT_TRUE(lay.valid);
    EXPECT_FALSE(lay.is_trans);
    EXPECT_EQ(lay.ld, 10u);

    // Col-major Trans.
    lay = cnd_classify_matrix_operand(4, 3, 1, 1, 1, 6, true);
    EXPECT_TRUE(lay.valid);
    EXPECT_TRUE(lay.is_trans);
    EXPECT_EQ(lay.ld, 6u);

    // Trans disallowed for output C.
    lay = cnd_classify_matrix_operand(4, 3, 1, 1, 1, 6, false);
    EXPECT_FALSE(lay.valid);

    // Negative & broadcast strides rejected from zero-copy.
    EXPECT_FALSE(cnd_classify_matrix_operand(4, 3, 1, -3, 1, -1, true).valid);
    EXPECT_FALSE(cnd_classify_matrix_operand(4, 3, 1, 0, 1, 1, true).valid);
    EXPECT_FALSE(cnd_classify_matrix_operand(4, 3, 1, 3, 1, 0, true).valid);

    // Non-unit inner stride rejected; overlapping pitch (< cols) rejected.
    EXPECT_FALSE(cnd_classify_matrix_operand(4, 3, 1, 6, 1, 2, true).valid);
    EXPECT_FALSE(cnd_classify_matrix_operand(4, 3, 1, 2, 1, 1, true).valid);

    // ConjTrans mapping rejects ConjNoTrans.
    bool tr = false, cj = false;
    EXPECT_TRUE(cnd_resolve_op_trans(false, false, tr, cj));
    EXPECT_FALSE(tr);
    EXPECT_FALSE(cj);
    EXPECT_TRUE(cnd_resolve_op_trans(true, false, tr, cj));
    EXPECT_TRUE(tr);
    EXPECT_FALSE(cj);
    EXPECT_TRUE(cnd_resolve_op_trans(true, true, tr, cj));
    EXPECT_TRUE(tr);
    EXPECT_TRUE(cj);
    EXPECT_FALSE(cnd_resolve_op_trans(false, true, tr, cj));

    // Scratch layout overflow check.
    ContractNdScratchLayout sl{};
    constexpr std::size_t kBig = std::size_t{1} << 40;
    EXPECT_EQ(cnd_compute_scratch_layout_checked(kBig, kBig, 2, 0, sl),
              ContractNdCheckStatus::overflow);
    EXPECT_EQ(cnd_compute_scratch_layout_checked(2, 3, 4, 100, sl),
              ContractNdCheckStatus::ok);
    EXPECT_EQ(sl.total_elems, 8u + 12u + 6u + 100u);
}

TEST(ContractNdTest, ZeroCopyGemmLoweringAllLayoutsAndMinimalScratch) {
    KEISAN_CONTRACT("tensor.contract_nd.reference", "core.expression.aliasing");

    // Large enough to require panel scratch (> small-GEMM threshold), so passing
    // strictly gemm_scratch_size (much smaller than contract_nd_scratch_size)
    // proves the zero-copy GEMM lowering path executes directly with no pack buffers.
    constexpr std::size_t m = 24, k = 32, n = 20;
    std::vector<double> a(m * k), b(k * n), c_init(m * n);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = 0.05 * static_cast<double>((i * 7) % 29) - 0.7;
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = 0.04 * static_cast<double>((i * 11) % 31) - 0.6;
    for (std::size_t i = 0; i < c_init.size(); ++i) c_init[i] = 0.03 * static_cast<double>((i * 5) % 19) - 0.3;

    const std::size_t gemm_need = keisan::gemm_scratch_size<double>(m, n, k);
    const std::size_t full_need = keisan::contract_nd_scratch_size<double>(
        std::array<std::size_t, 2>{m, k}, std::array<std::size_t, 2>{k, n},
        std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0}
    );
    ASSERT_LT(gemm_need, full_need);
    std::vector<double> zc_scratch(gemm_need);

    const double alpha = 1.5;
    const double beta = -0.25;

    // 1. NoTrans x NoTrans (rank-4 coalesced: A[4, 6, 4, 8], B[4, 8, 5, 4])
    {
        std::vector<double> c = c_init;
        keisan::TensorViewND<const double, 4> A_v(a.data(), {4, 6, 4, 8});
        keisan::TensorViewND<const double, 4> B_v(b.data(), {4, 8, 5, 4});
        keisan::TensorViewND<double, 4> C_v(c.data(), {4, 6, 5, 4});
        const auto exp = reference_contract_nd(
            a.data(), A_v.shape(), A_v.strides(),
            b.data(), B_v.shape(), B_v.strides(),
            c_init.data(), C_v.shape(), C_v.strides(),
            std::array<std::size_t, 2>{2, 3}, std::array<std::size_t, 2>{0, 1},
            alpha, beta
        );
        {
            ZeroMallocGuard guard("contract_nd_zero_copy_nt_nt");
            keisan::contract_nd(
                A_v, B_v, C_v,
                std::array<std::size_t, 2>{2, 3}, std::array<std::size_t, 2>{0, 1},
                alpha, beta, std::span<double>(zc_scratch)
            );
        }
        for (std::size_t i = 0; i < c.size(); ++i) {
            expect_near_scalar(c[i], exp[i], 1e-11, "rank-4 NoTrans x NoTrans");
        }
    }

    // 2. Trans x Trans: A[k, m] contracted on axis 0, B[n, k] contracted on axis 1
    {
        std::vector<double> c = c_init;
        keisan::TensorViewND<const double, 2> A_v(a.data(), {k, m});
        keisan::TensorViewND<const double, 2> B_v(b.data(), {n, k});
        keisan::TensorViewND<double, 2> C_v(c.data(), {m, n});
        const auto exp = reference_contract_nd(
            a.data(), A_v.shape(), A_v.strides(),
            b.data(), B_v.shape(), B_v.strides(),
            c_init.data(), C_v.shape(), C_v.strides(),
            std::array<std::size_t, 1>{0}, std::array<std::size_t, 1>{1},
            alpha, beta
        );
        {
            ZeroMallocGuard guard("contract_nd_zero_copy_tt");
            keisan::contract_nd(
                A_v, B_v, keisan::noalias(C_v),
                std::array<std::size_t, 1>{0}, std::array<std::size_t, 1>{1},
                alpha, beta, std::span<double>(zc_scratch)
            );
        }
        for (std::size_t i = 0; i < c.size(); ++i) {
            expect_near_scalar(c[i], exp[i], 1e-11, "Trans x Trans");
        }
    }

    // 3. Padded leading dimensions on A, B, and C
    {
        constexpr std::size_t lda = k + 5, ldb = n + 3, ldc = n + 7;
        std::vector<double> ap(m * lda, 99.0), bp(k * ldb, -99.0), cp(m * ldc, 42.0);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t p = 0; p < k; ++p)
                ap[i * lda + p] = a[i * k + p];
        for (std::size_t p = 0; p < k; ++p)
            for (std::size_t j = 0; j < n; ++j)
                bp[p * ldb + j] = b[p * n + j];
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                cp[i * ldc + j] = c_init[i * n + j];
        std::vector<double> cp_init = cp;

        keisan::TensorViewND<const double, 2> A_v(ap.data(), {m, k}, {static_cast<std::ptrdiff_t>(lda), 1});
        keisan::TensorViewND<const double, 2> B_v(bp.data(), {k, n}, {static_cast<std::ptrdiff_t>(ldb), 1});
        keisan::TensorViewND<double, 2> C_v(cp.data(), {m, n}, {static_cast<std::ptrdiff_t>(ldc), 1});
        const auto exp = reference_contract_nd(
            ap.data(), A_v.shape(), A_v.strides(),
            bp.data(), B_v.shape(), B_v.strides(),
            cp_init.data(), C_v.shape(), C_v.strides(),
            std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0},
            alpha, beta
        );
        keisan::contract_nd(
            A_v, B_v, C_v,
            std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0},
            alpha, beta, std::span<double>(zc_scratch)
        );
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                expect_near_scalar(cp[i * ldc + j], exp[i * n + j], 1e-11, "padded ld");
            }
            for (std::size_t j = n; j < ldc; ++j) {
                EXPECT_DOUBLE_EQ(cp[i * ldc + j], 42.0);
            }
        }
    }
}

TEST(ContractNdTest, ComplexConjTransAndConjNoTransFallback) {
    KEISAN_CONTRACT("tensor.contract_nd.reference");
    using C = std::complex<double>;

    constexpr std::size_t m = 10, k = 12, n = 8;
    std::vector<C> a(k * m), b(n * k), c_init(m * n);
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = C(0.1 * static_cast<double>(i % 13) - 0.5, 0.08 * static_cast<double>(i % 11) - 0.4);
    }
    for (std::size_t i = 0; i < b.size(); ++i) {
        b[i] = C(0.09 * static_cast<double>(i % 17) - 0.6, -0.07 * static_cast<double>(i % 9) + 0.3);
    }
    for (std::size_t i = 0; i < c_init.size(); ++i) {
        c_init[i] = C(0.05 * static_cast<double>(i % 7) - 0.1, 0.04 * static_cast<double>(i % 5) - 0.1);
    }
    const C alpha(1.2, -0.3);
    const C beta(0.4, 0.6);

    // 1. Zero-copy ConjTrans x ConjTrans (A[k, m] contracted on 0, B[n, k] contracted on 1)
    {
        std::vector<C> c = c_init;
        keisan::TensorViewND<const C, 2> A_v(a.data(), {k, m});
        keisan::TensorViewND<const C, 2> B_v(b.data(), {n, k});
        keisan::TensorViewND<C, 2> C_v(c.data(), {m, n});
        const std::size_t zc_need = keisan::gemm_scratch_size<C>(m, n, k);
        std::vector<C> zc_buf(zc_need);
        const auto exp = reference_contract_nd(
            a.data(), A_v.shape(), A_v.strides(),
            b.data(), B_v.shape(), B_v.strides(),
            c_init.data(), C_v.shape(), C_v.strides(),
            std::array<std::size_t, 1>{0}, std::array<std::size_t, 1>{1},
            alpha, beta, true, true
        );
        keisan::contract_nd(
            A_v, B_v, C_v,
            std::array<std::size_t, 1>{0}, std::array<std::size_t, 1>{1},
            alpha, beta, std::span<C>(zc_buf), keisan::ContractNdOptions{1, true, true}
        );
        for (std::size_t i = 0; i < c.size(); ++i) {
            expect_near_scalar(c[i], exp[i], 1e-11, "ConjTrans x ConjTrans zero-copy");
        }
    }

    // 2. ConjNoTrans (A[m, k] conjugated, contracted on 1) -> packed conjugation fallback
    {
        std::vector<C> c = c_init;
        keisan::TensorViewND<const C, 2> A_v(a.data(), {m, k});
        keisan::TensorViewND<const C, 2> B_v(b.data(), {k, n});
        keisan::TensorViewND<C, 2> C_v(c.data(), {m, n});
        const std::size_t need = keisan::contract_nd_scratch_size<C>(
            A_v.shape(), B_v.shape(),
            std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0}
        );
        std::vector<C> buf(need);
        const auto exp = reference_contract_nd(
            a.data(), A_v.shape(), A_v.strides(),
            b.data(), B_v.shape(), B_v.strides(),
            c_init.data(), C_v.shape(), C_v.strides(),
            std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0},
            alpha, beta, true, false
        );
        keisan::contract_nd(
            A_v, B_v, C_v,
            std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0},
            alpha, beta, std::span<C>(buf), keisan::ContractNdOptions{1, true, false}
        );
        for (std::size_t i = 0; i < c.size(); ++i) {
            expect_near_scalar(c[i], exp[i], 1e-11, "ConjNoTrans packed fallback");
        }

        // Direct zero-alloc path with conjugation.
        c = c_init;
        keisan::contract_nd(
            A_v, B_v, keisan::noalias(C_v),
            std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0},
            alpha, beta, std::span<C>{}, keisan::ContractNdOptions{1, true, false}
        );
        for (std::size_t i = 0; i < c.size(); ++i) {
            expect_near_scalar(c[i], exp[i], 1e-11, "ConjNoTrans direct fallback");
        }
    }
}

TEST(ContractNdTest, NonContiguousPermutedAxesAliasingAndNegativeStrides) {
    KEISAN_CONTRACT("tensor.contract_nd.reference", "core.expression.aliasing");

    // 1. Non-coalesceable permuted rank-4 contraction (exercises zero-%/zero-/ odometer + chunk pack).
    {
        constexpr std::size_t d0 = 3, d1 = 2, d2 = 4, d3 = 2;
        std::vector<double> a(d0 * d1 * d2 * d3), b(d1 * d3 * 3);
        for (std::size_t i = 0; i < a.size(); ++i) a[i] = 0.1 * static_cast<double>(i + 1) - 1.5;
        for (std::size_t i = 0; i < b.size(); ++i) b[i] = 0.15 * static_cast<double>(i + 1) - 0.8;
        std::vector<double> c_init(d0 * d2 * 3, 0.25);
        std::vector<double> c_pack = c_init, c_direct = c_init;

        keisan::TensorViewND<const double, 4> A_v(a.data(), {d0, d1, d2, d3});
        keisan::TensorViewND<const double, 3> B_v(b.data(), {d1, d3, 3});
        keisan::TensorViewND<double, 3> Cp_v(c_pack.data(), {d0, d2, 3});
        keisan::TensorViewND<double, 3> Cd_v(c_direct.data(), {d0, d2, 3});
        const std::array<std::size_t, 2> ax_a{1, 3};
        const std::array<std::size_t, 2> ax_b{0, 1};

        const auto exp = reference_contract_nd(
            a.data(), A_v.shape(), A_v.strides(),
            b.data(), B_v.shape(), B_v.strides(),
            c_init.data(), Cp_v.shape(), Cp_v.strides(),
            ax_a, ax_b, 2.0, -0.5
        );
        const std::size_t need = keisan::contract_nd_scratch_size<double>(
            A_v.shape(), B_v.shape(), ax_a, ax_b
        );
        std::vector<double> buf(need);
        keisan::contract_nd(A_v, B_v, Cp_v, ax_a, ax_b, 2.0, -0.5, std::span<double>(buf));
        keisan::contract_nd(A_v, B_v, Cd_v, ax_a, ax_b, 2.0, -0.5, std::span<double>{});

        for (std::size_t i = 0; i < exp.size(); ++i) {
            expect_near_scalar(c_pack[i], exp[i], 1e-11, "permuted packed");
            expect_near_scalar(c_direct[i], exp[i], 1e-11, "permuted direct");
        }
    }

    // 2. Aliasing: square matrix A = alpha * A * A + beta * A with scratch.
    {
        constexpr std::size_t n = 6;
        std::vector<double> buf(n * n);
        for (std::size_t i = 0; i < buf.size(); ++i) buf[i] = 0.2 * static_cast<double>((i * 5) % 13) - 1.0;
        const std::vector<double> orig = buf;
        keisan::TensorViewND<const double, 2> A_v(buf.data(), {n, n});
        keisan::TensorViewND<const double, 2> B_v(buf.data(), {n, n});
        keisan::TensorViewND<double, 2> C_v(buf.data(), {n, n});
        const std::array<std::size_t, 1> ax_a{1}, ax_b{0};
        const auto exp = reference_contract_nd(
            orig.data(), A_v.shape(), A_v.strides(),
            orig.data(), B_v.shape(), B_v.strides(),
            orig.data(), C_v.shape(), C_v.strides(),
            ax_a, ax_b, 1.5, -0.5
        );
        const std::size_t need = keisan::contract_nd_scratch_size<double>(
            A_v.shape(), B_v.shape(), ax_a, ax_b
        );
        std::vector<double> scratch(need);
        keisan::contract_nd(A_v, B_v, C_v, ax_a, ax_b, 1.5, -0.5, std::span<double>(scratch));
        for (std::size_t i = 0; i < exp.size(); ++i) {
            expect_near_scalar(buf[i], exp[i], 1e-11, "aliased A = A * A");
        }
    }

    // 3. Negative strides (checked with scratch, and noalias direct).
    {
        constexpr std::size_t m = 3, k = 4, n = 2;
        std::vector<double> a(m * k), b(k * n), c_init(m * n, 1.0);
        for (std::size_t i = 0; i < a.size(); ++i) a[i] = static_cast<double>(i + 1);
        for (std::size_t i = 0; i < b.size(); ++i) b[i] = 0.5 * static_cast<double>(i + 1);
        keisan::TensorViewND<const double, 2> A_rev(
            a.data() + (m * k - 1), {m, k}, {-static_cast<std::ptrdiff_t>(k), -1}
        );
        keisan::TensorViewND<const double, 2> B_v(b.data(), {k, n});
        std::vector<double> c1 = c_init, c2 = c_init;
        keisan::TensorViewND<double, 2> C1_v(c1.data(), {m, n});
        keisan::TensorViewND<double, 2> C2_v(c2.data(), {m, n});
        const std::array<std::size_t, 1> ax_a{1}, ax_b{0};
        const auto exp = reference_contract_nd(
            A_rev.data(), A_rev.shape(), A_rev.strides(),
            B_v.data(), B_v.shape(), B_v.strides(),
            c_init.data(), C1_v.shape(), C1_v.strides(),
            ax_a, ax_b, 1.0, 2.0
        );
        const std::size_t need = keisan::contract_nd_scratch_size<double>(
            A_rev.shape(), B_v.shape(), ax_a, ax_b
        );
        std::vector<double> scratch(need);
        keisan::contract_nd(A_rev, B_v, C1_v, ax_a, ax_b, 1.0, 2.0, std::span<double>(scratch));
        keisan::contract_nd(A_rev, B_v, keisan::noalias(C2_v), ax_a, ax_b, 1.0, 2.0, std::span<double>{});
        for (std::size_t i = 0; i < exp.size(); ++i) {
            expect_near_scalar(c1[i], exp[i], 1e-12, "neg-stride checked scratch");
            expect_near_scalar(c2[i], exp[i], 1e-12, "neg-stride noalias direct");
        }
    }
}

TEST(ContractNdTest, ParallelGemmLoweringAndWorkspaceArena) {
    KEISAN_CONTRACT("tensor.contract_nd.reference");
    // Size above kGemmParallelMinOps (64 * 64 * 32 = 131072 >= 65536).
    constexpr std::size_t m = 64, k = 32, n = 64;
    std::vector<double> a(m * k), b(k * n), c_init(m * n);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = 0.02 * static_cast<double>((i * 3) % 41) - 0.4;
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = 0.02 * static_cast<double>((i * 7) % 37) - 0.35;
    for (std::size_t i = 0; i < c_init.size(); ++i) c_init[i] = 0.01 * static_cast<double>((i * 5) % 23) - 0.1;

    keisan::TensorViewND<const double, 2> A_v(a.data(), {m, k});
    keisan::TensorViewND<const double, 2> B_v(b.data(), {k, n});
    const std::array<std::size_t, 1> ax_a{1}, ax_b{0};

    std::vector<double> c_ref = c_init;
    keisan::TensorViewND<double, 2> Cref_v(c_ref.data(), {m, n});
    const std::size_t max_need = keisan::contract_nd_scratch_size<double>(
        A_v.shape(), B_v.shape(), ax_a, ax_b, 4
    );
    keisan::WorkspaceArena arena((max_need + 1024) * sizeof(double));

    keisan::contract_nd(A_v, B_v, Cref_v, ax_a, ax_b, arena, 1.25, -0.5, std::size_t{1});

    for (std::size_t t : {std::size_t{0}, std::size_t{2}, std::size_t{4}}) {
        std::vector<double> c_par = c_init;
        keisan::TensorViewND<double, 2> Cpar_v(c_par.data(), {m, n});
        const std::size_t t_need = keisan::contract_nd_scratch_size<double>(
            A_v.shape(), B_v.shape(), ax_a, ax_b, t
        );
        std::vector<double> scratch(t_need);
        // Warm up OpenMP thread pool before asserting zero heap allocations per call.
        keisan::contract_nd(A_v, B_v, Cpar_v, ax_a, ax_b, 1.25, -0.5, std::span<double>(scratch), t);
        c_par = c_init;
        {
            ZeroMallocGuard guard("contract_nd_parallel_span");
            keisan::contract_nd(A_v, B_v, Cpar_v, ax_a, ax_b, 1.25, -0.5, std::span<double>(scratch), t);
        }
        for (std::size_t i = 0; i < c_ref.size(); ++i) {
            expect_near_scalar(c_par[i], c_ref[i], 1e-11, "parallel span parity");
        }

        c_par = c_init;
        keisan::WorkspaceArena par_arena((t_need + 1024) * sizeof(double));
        {
            ZeroMallocGuard guard("contract_nd_parallel_arena");
            keisan::contract_nd(A_v, B_v, keisan::noalias(Cpar_v), ax_a, ax_b, par_arena, 1.25, -0.5, t);
        }
        for (std::size_t i = 0; i < c_ref.size(); ++i) {
            expect_near_scalar(c_par[i], c_ref[i], 1e-11, "parallel arena parity");
        }
    }
}

TEST(ContractNdTest, HighRankAbove32HelpersAndScaleOnly) {
    KEISAN_CONTRACT("tensor.contract_nd.reference");
    // Rank 34 (> 32) tests the single deduplicated high-rank fallback paths in
    // pack_tensor_to_mat_mk, pack_tensor_to_mat_kn, and contract_nd_scale_only.
    constexpr std::size_t R = 34;
    std::array<std::size_t, R> shape{};
    shape.fill(1);
    shape[0] = 2;
    shape[17] = 3;
    shape[32] = 2;
    shape[33] = 2;
    std::array<std::ptrdiff_t, R> strides{};
    std::size_t numel = 0;
    ASSERT_TRUE(keisan::detail::compute_contiguous_strides_checked(shape, strides, numel));
    ASSERT_EQ(numel, 24u);

    std::vector<double> data(numel);
    for (std::size_t i = 0; i < numel; ++i) {
        data[i] = static_cast<double>(i + 1);
    }

    // Free axes = 33 axes (excluding axis 17) -> > kContractNdMaxStackRank (32).
    std::vector<std::size_t> free_axes;
    for (std::size_t d = 0; d < R; ++d) {
        if (d != 17) free_axes.push_back(d);
    }
    const std::array<std::size_t, 1> contract_axes{17};

    std::vector<double> mk(8 * 3, 0.0);
    std::vector<double> kn(3 * 8, 0.0);
    keisan::detail::pack_tensor_to_mat_mk(
        data.data(), shape, strides, free_axes, contract_axes, 8, 3, mk.data()
    );
    keisan::detail::pack_tensor_to_mat_kn(
        data.data(), shape, strides, contract_axes, free_axes, 3, 8, kn.data()
    );
    for (std::size_t mi = 0; mi < 8; ++mi) {
        for (std::size_t ki = 0; ki < 3; ++ki) {
            EXPECT_DOUBLE_EQ(mk[mi * 3 + ki], kn[ki * 8 + mi]);
        }
    }

    // High-rank scale-only with beta != 0 and beta == 0.
    std::vector<double> scaled = data;
    keisan::detail::contract_nd_scale_only(scaled.data(), shape, strides, numel, 2.5);
    for (std::size_t i = 0; i < numel; ++i) {
        EXPECT_DOUBLE_EQ(scaled[i], 2.5 * data[i]);
    }
    keisan::detail::contract_nd_scale_only(scaled.data(), shape, strides, numel, 0.0);
    for (std::size_t i = 0; i < numel; ++i) {
        EXPECT_DOUBLE_EQ(scaled[i], 0.0);
    }
}

TEST(ContractNdTest, ZeroExtentAndRank32Boundary) {
    KEISAN_CONTRACT("tensor.contract_nd.reference");
    // K == 0 scales C by beta without reading A or B.
    std::vector<double> c{1.0, 2.0, 3.0, 4.0};
    keisan::TensorViewND<const double, 2> A0(nullptr, {2, 0});
    keisan::TensorViewND<const double, 2> B0(nullptr, {0, 2});
    keisan::TensorViewND<double, 2> C_v(c.data(), {2, 2});
    keisan::contract_nd(
        A0, B0, C_v,
        std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0},
        3.0, 2.0, std::span<double>{}
    );
    EXPECT_DOUBLE_EQ(c[0], 2.0);
    EXPECT_DOUBLE_EQ(c[3], 8.0);

    // Rank 32 (max allowed by public contract_nd).
    constexpr std::size_t R = 32;
    std::array<std::size_t, R> sh{};
    sh.fill(1);
    sh[0] = 2;
    sh[31] = 3;
    std::array<std::ptrdiff_t, R> st{};
    std::size_t numel = 0;
    ASSERT_TRUE(keisan::detail::compute_contiguous_strides_checked(sh, st, numel));
    std::vector<double> a{1, 2, 3, 4, 5, 6};
    std::array<double, 3> b{10, 20, 30};
    std::array<double, 2> out{};
    std::array<std::size_t, 1> shb{3};
    std::array<std::ptrdiff_t, 1> stb{1};
    // 31 free axes in A + 0 free axes in B => output rank must be 31.
    std::array<std::size_t, 31> shc{};
    std::array<std::ptrdiff_t, 31> stc{};
    shc.fill(1);
    stc.fill(1);
    shc[0] = 2;
    keisan::DynTensorView<const double> dA(a.data(), sh, st);
    keisan::DynTensorView<const double> dB(b.data(), shb, stb);
    keisan::DynTensorView<double> dC(out.data(), shc, stc);
    keisan::contract_nd(
        dA, dB, dC,
        std::array<std::size_t, 1>{31}, std::array<std::size_t, 1>{0},
        1.0, 0.0
    );
    EXPECT_DOUBLE_EQ(out[0], 140.0);
    EXPECT_DOUBLE_EQ(out[1], 320.0);
}

} // namespace
