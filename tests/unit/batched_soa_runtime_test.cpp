#include <gtest/gtest.h>
#include "support/contract.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#if defined(_OPENMP)
#include <omp.h>
#endif
#include <vector>

#include "keisan/ktensor.hpp"
#include "support/zero_malloc.hpp"

namespace {

template<typename T>
void fill_well_conditioned_system(
    std::size_t n,
    std::size_t batch_size,
    std::uint64_t seed,
    std::vector<T>& mat_buf,
    std::vector<T>& rhs_buf,
    std::vector<T>& ref_x_buf
) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    mat_buf.assign(n * n * batch_size, T{0});
    rhs_buf.assign(n * batch_size, T{0});
    ref_x_buf.assign(n * batch_size, T{0});

    for (std::size_t b = 0; b < batch_size; ++b) {
        std::vector<T> a(n * n);
        std::vector<T> x_true(n);
        for (std::size_t r = 0; r < n; ++r) {
            T row_sum{0};
            for (std::size_t c = 0; c < n; ++c) {
                const T v = static_cast<T>(dist(rng));
                a[r * n + c] = v;
                if (c != r) {
                    row_sum += std::abs(v);
                }
            }
            // Strictly diagonally dominant (with sign flip so pivoting still activates on varied magnitudes)
            const T sign = ((r + b) % 2 == 0) ? T{1} : T{-1};
            a[r * n + r] = sign * (row_sum + static_cast<T>(2.0) + static_cast<T>(0.25 * (r % 5)));
            x_true[r] = static_cast<T>(dist(rng));
        }

        // Force row pivoting by swapping row 0 and last row for odd batches when n > 1
        if (n > 1 && (b % 2 == 1)) {
            for (std::size_t c = 0; c < n; ++c) {
                std::swap(a[c], a[(n - 1) * n + c]);
            }
        }

        for (std::size_t r = 0; r < n; ++r) {
            T sum{0};
            for (std::size_t c = 0; c < n; ++c) {
                const T v = a[r * n + c];
                mat_buf[(r * n + c) * batch_size + b] = v;
                sum += v * x_true[c];
            }
            rhs_buf[r * batch_size + b] = sum;
            ref_x_buf[r * batch_size + b] = x_true[r];
        }
    }
}

template<typename T>
void expect_solution_matches(
    std::size_t n,
    std::size_t batch_size,
    const std::vector<T>& sol_buf,
    const std::vector<T>& ref_x_buf,
    double tol
) {
    for (std::size_t b = 0; b < batch_size; ++b) {
        for (std::size_t r = 0; r < n; ++r) {
            const double actual = static_cast<double>(sol_buf[r * batch_size + b]);
            const double expected = static_cast<double>(ref_x_buf[r * batch_size + b]);
            const double err = std::abs(actual - expected);
            const double bound = tol * (1.0 + std::abs(expected));
            ASSERT_LE(err, bound) << "n=" << n << " b=" << b << " r=" << r
                                  << " actual=" << actual << " expected=" << expected;
        }
    }
}

template<typename T>
void run_runtime_accuracy_case(std::size_t n, std::size_t batch_size, std::uint64_t seed) {
    std::vector<T> mat_buf;
    std::vector<T> rhs_buf;
    std::vector<T> ref_x_buf;
    fill_well_conditioned_system<T>(n, batch_size, seed, mat_buf, rhs_buf, ref_x_buf);

    std::vector<T> sol_buf(n * batch_size, T{0});
    keisan::SoaDynamicBatchView<const T> mat_v(mat_buf.data(), n * n, batch_size);
    keisan::SoaDynamicBatchView<const T> rhs_v(rhs_buf.data(), n, batch_size);
    keisan::SoaDynamicBatchView<T> sol_v(sol_buf.data(), n, batch_size);

    const std::size_t solve_bytes = keisan::batched_soa_solve_scratch_size<T>(n);
    std::vector<std::byte> solve_scratch(solve_bytes + 7);
    // Deliberately offset by +1 byte to prove arbitrary byte alignment safety
    std::span<std::byte> unaligned_scratch(solve_scratch.data() + 1, solve_bytes);

    keisan::BatchSolveResult s_res{};
    {
        ZeroMallocGuard guard("try_solve_batched_soa_runtime_scratch");
        s_res = keisan::try_solve_batched_soa<T>(n, mat_v, rhs_v, sol_v, unaligned_scratch);
    }
    ASSERT_TRUE(s_res.ok) << "failed at " << s_res.failed_batch_index;

    const double tol = std::is_same_v<T, float> ? 5e-4 : 1e-11;
    expect_solution_matches<T>(n, batch_size, sol_buf, ref_x_buf, tol);

    // Arena-backed SoaDynamicLuWorkspace + WorkspaceArena scratch
    const std::size_t ws_bytes = keisan::SoaDynamicLuWorkspace<T>::required_bytes(n, batch_size);
    const std::size_t fac_bytes = keisan::batched_soa_lu_factor_scratch_size<T>(n);
    const std::size_t lsol_bytes = keisan::batched_soa_lu_solve_scratch_size<T>(n);
    keisan::WorkspaceArena arena(ws_bytes + fac_bytes + lsol_bytes + 256);

    keisan::SoaDynamicLuWorkspace<T> ws(arena, n, batch_size);
    const std::size_t used_after_ws = arena.allocated_bytes();

    keisan::BatchSolveResult lu_res{};
    {
        ZeroMallocGuard guard("try_lu_factor_batched_soa_runtime_arena");
        lu_res = keisan::try_lu_factor_batched_soa<T>(mat_v, ws, arena);
    }
    ASSERT_TRUE(lu_res.ok) << "LU failed at " << lu_res.failed_batch_index;
    EXPECT_EQ(arena.allocated_bytes(), used_after_ws); // WorkspaceArena::Scope restored

    std::fill(sol_buf.begin(), sol_buf.end(), T{0});
    keisan::BatchSolveResult ls_res{};
    {
        ZeroMallocGuard guard("try_lu_solve_batched_soa_runtime_arena");
        ls_res = keisan::try_lu_solve_batched_soa<T>(ws, rhs_v, sol_v, arena);
    }
    ASSERT_TRUE(ls_res.ok) << "LU solve failed at " << ls_res.failed_batch_index;
    EXPECT_EQ(arena.allocated_bytes(), used_after_ws);
    expect_solution_matches<T>(n, batch_size, sol_buf, ref_x_buf, tol);

    // In-place aliasing: rhs == sol and mat == lu
    std::vector<T> rhs_inplace = rhs_buf;
    keisan::SoaDynamicBatchView<T> rhs_ip_v(rhs_inplace.data(), n, batch_size);
    ASSERT_TRUE(keisan::try_solve_batched_soa<T>(
        n, mat_v, keisan::SoaDynamicBatchView<const T>(rhs_ip_v), rhs_ip_v, arena).ok);
    expect_solution_matches<T>(n, batch_size, rhs_inplace, ref_x_buf, tol);

    std::vector<T> mat_inplace = mat_buf;
    std::vector<std::size_t> piv_inplace((n > 1 ? n - 1 : 0) * batch_size, 0);
    keisan::SoaDynamicLuWorkspace<T> ws_ip(mat_inplace.data(), piv_inplace.data(), n, batch_size);
    keisan::SoaDynamicBatchView<const T> mat_ip_const(mat_inplace.data(), n * n, batch_size);
    ASSERT_TRUE(keisan::try_lu_factor_batched_soa<T>(mat_ip_const, ws_ip, arena).ok);
    rhs_inplace = rhs_buf;
    keisan::SoaDynamicBatchView<T> rhs_ip2_v(rhs_inplace.data(), n, batch_size);
    keisan::lu_solve_batched_soa<T>(
        ws_ip, keisan::SoaDynamicBatchView<const T>(rhs_ip2_v), rhs_ip2_v, arena);
    expect_solution_matches<T>(n, batch_size, rhs_inplace, ref_x_buf, tol);
}

} // namespace

TEST(BatchedSoaRuntimeChecksTest, LayoutOverflowAndBoundsLeafKernels) {
    KEISAN_CONTRACT("tensor.batched_soa.overloads");
    using namespace keisan::detail;
    const std::size_t max_sz = std::numeric_limits<std::size_t>::max();

    std::size_t out = 0;
    EXPECT_TRUE(bsoa_checked_mul(0, max_sz, out));
    EXPECT_EQ(out, 0U);
    EXPECT_FALSE(bsoa_checked_mul(max_sz, 2, out));
    EXPECT_FALSE(bsoa_checked_add(max_sz, 1, out));
    EXPECT_FALSE(bsoa_align_up_checked(1, 3, out));
    EXPECT_TRUE(bsoa_align_up_checked(9, 8, out));
    EXPECT_EQ(out, 16U);

    EXPECT_EQ(check_pivot_type_range(1, 0), BatchedSoaCheckStatus::ok);
    EXPECT_EQ(check_pivot_type_range(256, 255), BatchedSoaCheckStatus::ok);
    EXPECT_EQ(check_pivot_type_range(257, 255), BatchedSoaCheckStatus::pivot_type_overflow);

    EXPECT_EQ(check_pivot_index_bounds(0, 0, 0), BatchedSoaCheckStatus::invalid_dimension);
    EXPECT_EQ(check_pivot_index_bounds(5, 5, 5), BatchedSoaCheckStatus::invalid_dimension);
    EXPECT_EQ(check_pivot_index_bounds(5, 2, 1), BatchedSoaCheckStatus::invalid_pivot_index);
    EXPECT_EQ(check_pivot_index_bounds(5, 2, 5), BatchedSoaCheckStatus::invalid_pivot_index);
    EXPECT_EQ(check_pivot_index_bounds(5, 2, 2), BatchedSoaCheckStatus::ok);
    EXPECT_EQ(check_pivot_index_bounds(5, 2, 4), BatchedSoaCheckStatus::ok);

    std::size_t off = 0;
    EXPECT_EQ(check_soa_stride_and_offset(4, 10, 9, 0, off), BatchedSoaCheckStatus::invalid_stride);
    EXPECT_EQ(check_soa_stride_and_offset(4, 10, 10, 4, off), BatchedSoaCheckStatus::invalid_dimension);
    EXPECT_EQ(check_soa_stride_and_offset(4, 10, max_sz / 2, 1, off), BatchedSoaCheckStatus::overflow);
    EXPECT_EQ(check_soa_stride_and_offset(4, 10, 16, 3, off), BatchedSoaCheckStatus::ok);
    EXPECT_EQ(off, 48U);

    SoaDynamicLuLayout lu{};
    EXPECT_EQ(compute_dynamic_lu_workspace_layout_checked(0, 8, 8, 8, 8, 8, max_sz, lu),
              BatchedSoaCheckStatus::invalid_dimension);
    EXPECT_EQ(compute_dynamic_lu_workspace_layout_checked(300, 4, 8, 8, 1, 1, 255, lu),
              BatchedSoaCheckStatus::pivot_type_overflow);
    EXPECT_EQ(compute_dynamic_lu_workspace_layout_checked(max_sz, 2, 8, 8, 8, 8, max_sz, lu),
              BatchedSoaCheckStatus::overflow);
    EXPECT_EQ(compute_dynamic_lu_workspace_layout_checked(1, 5, 8, 8, 1, 1, 255, lu),
              BatchedSoaCheckStatus::ok);
    EXPECT_EQ(lu.pivot_components, 0U);
    EXPECT_EQ(lu.total_bytes, 40U);

    SoaDynamicScratchLayout scr{};
    EXPECT_EQ(compute_dynamic_scratch_layout_checked(
                  BatchedSoaKernelKind::solve, 0, 4, 1, 8, 8, 8, 8, scr),
              BatchedSoaCheckStatus::ok);
    EXPECT_EQ(scr.total_bytes, 0U);
    EXPECT_EQ(compute_dynamic_scratch_layout_checked(
                  BatchedSoaKernelKind::solve, max_sz, 4, 1, 8, 8, 8, 8, scr),
              BatchedSoaCheckStatus::overflow);
    EXPECT_EQ(compute_dynamic_scratch_layout_checked(
                  BatchedSoaKernelKind::lu_factor, 64, 4, 4, 8, 8, 8, 8, scr),
              BatchedSoaCheckStatus::ok);
    EXPECT_EQ(scr.slice_align, 64U);
    EXPECT_EQ(scr.total_bytes, 63U + 4U * scr.per_thread_bytes);
}

TEST(BatchedSoaRuntimeTest, AccuracyAcrossSizesDoubleAndFloat) {
    KEISAN_CONTRACT("tensor.batched_soa.lu_accuracy");
#if defined(_OPENMP)
    int warmup_sum = 0;
    #pragma omp parallel reduction(+:warmup_sum)
    { warmup_sum += 1; }
    (void)warmup_sum;
#endif
    const std::size_t dims[] = {1, 17, 32, 48, 64, 96};
    const std::size_t batches[] = {1, 5, 11, 19};
    std::uint64_t seed = 9100;
    for (std::size_t n : dims) {
        for (std::size_t b : batches) {
            if (n >= 64 && b > 11) {
                continue;
            }
            run_runtime_accuracy_case<double>(n, b, seed++);
            run_runtime_accuracy_case<float>(n, b, seed++);
        }
    }
}

TEST(BatchedSoaRuntimeTest, SingularAndNonFinitePerLaneSemantics) {
    KEISAN_CONTRACT("sparse.batched_soa.singularity");
    const std::size_t dims[] = {1, 17, 32, 48, 64};
    for (std::size_t n : dims) {
        constexpr std::size_t B = 13; // exercises multiple SIMD chunks + scalar tail
        std::vector<double> mat_buf;
        std::vector<double> rhs_buf;
        std::vector<double> ref_x_buf;
        fill_well_conditioned_system<double>(n, B, 4200 + n, mat_buf, rhs_buf, ref_x_buf);

        // Inject:
        // - lane 2: NaN entry (non-finite, inside SIMD chunk 0)
        // - lane 6: singular zero matrix (inside SIMD chunk 1)
        // - lane 10: +Inf entry (inside tail or chunk 2)
        // - lane 12: singular zero column (scalar tail)
        mat_buf[0 * B + 2] = std::numeric_limits<double>::quiet_NaN();
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t c = 0; c < n; ++c) {
                mat_buf[(r * n + c) * B + 6] = 0.0;
            }
        }
        mat_buf[(n * n - 1) * B + 10] = std::numeric_limits<double>::infinity();
        const std::size_t zcol = (n > 1) ? 1 : 0;
        for (std::size_t r = 0; r < n; ++r) {
            mat_buf[(r * n + zcol) * B + 12] = 0.0;
        }

        auto is_bad = [](std::size_t b) {
            return b == 2 || b == 6 || b == 10 || b == 12;
        };

        std::vector<double> sol_buf(n * B, -777.25);
        std::vector<double> lu_buf(n * n * B, -555.5);
        std::vector<std::size_t> piv_buf((n > 1 ? n - 1 : 1) * B, 999999U);

        const std::size_t s_bytes = keisan::batched_soa_solve_scratch_size<double>(n);
        const std::size_t f_bytes = keisan::batched_soa_lu_factor_scratch_size<double>(n);
        std::vector<std::byte> scratch(std::max(s_bytes, f_bytes));

        keisan::SoaDynamicBatchView<const double> mat_v(mat_buf.data(), n * n, B);
        keisan::SoaDynamicBatchView<const double> rhs_v(rhs_buf.data(), n, B);
        keisan::SoaDynamicBatchView<double> sol_v(sol_buf.data(), n, B);
        keisan::SoaDynamicBatchView<double> lu_v(lu_buf.data(), n * n, B);
        keisan::SoaDynamicBatchView<std::size_t> piv_v(piv_buf.data(), (n > 1 ? n - 1 : 0), B);

        const auto s_res = keisan::try_solve_batched_soa<double>(n, mat_v, rhs_v, sol_v, scratch);
        EXPECT_FALSE(s_res.ok);
        EXPECT_EQ(s_res.failed_batch_index, 2U);

        for (std::size_t b = 0; b < B; ++b) {
            for (std::size_t r = 0; r < n; ++r) {
                if (is_bad(b)) {
                    EXPECT_EQ(sol_v[r][b], -777.25) << "n=" << n << " b=" << b << " r=" << r;
                } else {
                    const double err = std::abs(sol_v[r][b] - ref_x_buf[r * B + b]);
                    EXPECT_LE(err, 1e-11 * (1.0 + std::abs(ref_x_buf[r * B + b])));
                }
            }
        }

        const auto f_res = keisan::try_lu_factor_batched_soa<double>(n, mat_v, lu_v, piv_v, scratch);
        EXPECT_FALSE(f_res.ok);
        EXPECT_EQ(f_res.failed_batch_index, 2U);

        for (std::size_t b = 0; b < B; ++b) {
            if (is_bad(b)) {
                for (std::size_t i = 0; i < n * n; ++i) {
                    EXPECT_EQ(lu_v[i][b], -555.5);
                }
                if (n > 1) {
                    for (std::size_t i = 0; i + 1 < n; ++i) {
                        EXPECT_EQ(piv_v[i][b], 999999U);
                    }
                }
            }
        }
    }
}

TEST(BatchedSoaRuntimeTest, LuSolveRejectsCorruptPivotAndNonFiniteLu) {
    KEISAN_CONTRACT("sparse.batched_soa.singularity");
    constexpr std::size_t n = 17;
    constexpr std::size_t B = 10;
    std::vector<double> mat_buf;
    std::vector<double> rhs_buf;
    std::vector<double> ref_x_buf;
    fill_well_conditioned_system<double>(n, B, 5500, mat_buf, rhs_buf, ref_x_buf);

    std::vector<double> lu_buf(n * n * B, 0.0);
    std::vector<std::size_t> piv_buf((n - 1) * B, 0);
    keisan::SoaDynamicBatchView<const double> mat_v(mat_buf.data(), n * n, B);
    keisan::SoaDynamicBatchView<const double> rhs_v(rhs_buf.data(), n, B);
    keisan::SoaDynamicLuWorkspace<double> ws(lu_buf.data(), piv_buf.data(), n, B);

    const std::size_t f_bytes = keisan::batched_soa_lu_factor_scratch_size<double>(n);
    const std::size_t ls_bytes = keisan::batched_soa_lu_solve_scratch_size<double>(n);
    std::vector<std::byte> scratch(std::max(f_bytes, ls_bytes));

    ASSERT_TRUE(keisan::try_lu_factor_batched_soa<double>(mat_v, ws, scratch).ok);

    // Corrupt lane 1 (invalid pivot >= n) and lane 9 (tail, NaN LU entry)
    piv_buf[0 * B + 1] = n + 5;
    lu_buf[0 * B + 9] = std::numeric_limits<double>::quiet_NaN();

    std::vector<double> sol_buf(n * B, -123.5);
    keisan::SoaDynamicBatchView<double> sol_v(sol_buf.data(), n, B);
    const auto res = keisan::try_lu_solve_batched_soa<double>(ws, rhs_v, sol_v, scratch);
    EXPECT_FALSE(res.ok);
    EXPECT_EQ(res.failed_batch_index, 1U);

    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t r = 0; r < n; ++r) {
            if (b == 1 || b == 9) {
                EXPECT_EQ(sol_v[r][b], -123.5);
            } else {
                const double err = std::abs(sol_v[r][b] - ref_x_buf[r * B + b]);
                EXPECT_LE(err, 1e-11 * (1.0 + std::abs(ref_x_buf[r * B + b])));
            }
        }
    }
}

TEST(BatchedSoaRuntimeTest, RawPtrStridedAndSubnormalDivFallback) {
    KEISAN_CONTRACT("tensor.batched_soa.lu_accuracy");
    constexpr std::size_t n = 48;
    constexpr std::size_t B = 7;
    constexpr std::size_t stride = 12;
    std::vector<double> mat_tight;
    std::vector<double> rhs_tight;
    std::vector<double> ref_tight;
    fill_well_conditioned_system<double>(n, B, 7700, mat_tight, rhs_tight, ref_tight);

    std::vector<double> mat_buf(n * n * stride, 0.0);
    std::vector<double> rhs_buf(n * stride, 0.0);
    std::vector<double> sol_buf(n * stride, 0.0);
    std::vector<double> lu_buf(n * n * stride, 0.0);
    std::vector<std::uint16_t> piv_buf((n - 1) * stride, 0);

    std::vector<const double*> mat_ptrs(n * n);
    std::vector<const double*> rhs_ptrs(n);
    std::vector<double*> sol_ptrs(n);
    std::vector<double*> lu_ptrs(n * n);
    std::vector<std::uint16_t*> piv_ptrs(n - 1);
    for (std::size_t i = 0; i < n * n; ++i) {
        mat_ptrs[i] = mat_buf.data() + i * stride;
        lu_ptrs[i] = lu_buf.data() + i * stride;
        for (std::size_t b = 0; b < B; ++b) {
            mat_buf[i * stride + b] = mat_tight[i * B + b];
        }
    }
    for (std::size_t r = 0; r < n; ++r) {
        rhs_ptrs[r] = rhs_buf.data() + r * stride;
        sol_ptrs[r] = sol_buf.data() + r * stride;
        for (std::size_t b = 0; b < B; ++b) {
            rhs_buf[r * stride + b] = rhs_tight[r * B + b];
        }
    }
    for (std::size_t i = 0; i + 1 < n; ++i) {
        piv_ptrs[i] = piv_buf.data() + i * stride;
    }

    const std::size_t s_bytes = keisan::batched_soa_solve_scratch_size<double>(n);
    const std::size_t f_bytes = keisan::batched_soa_lu_factor_scratch_size<double, std::uint16_t>(n);
    const std::size_t ls_bytes = keisan::batched_soa_lu_solve_scratch_size<double>(n);
    std::vector<std::byte> scratch(std::max({s_bytes, f_bytes, ls_bytes}));

    ASSERT_TRUE(keisan::try_solve_batched_soa<double>(
        n, mat_ptrs.data(), rhs_ptrs.data(), sol_ptrs.data(), B, scratch).ok);
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t r = 0; r < n; ++r) {
            EXPECT_LE(std::abs(sol_ptrs[r][b] - ref_tight[r * B + b]), 1e-11 * (1.0 + std::abs(ref_tight[r * B + b])));
        }
    }

    ASSERT_TRUE((keisan::try_lu_factor_batched_soa<double, std::uint16_t>(
        n, mat_ptrs.data(), lu_ptrs.data(), piv_ptrs.data(), B, scratch).ok));
    std::fill(sol_buf.begin(), sol_buf.end(), 0.0);
    std::vector<const double*> lu_cptrs(n * n);
    std::vector<const std::uint16_t*> piv_cptrs(n - 1);
    for (std::size_t i = 0; i < n * n; ++i) lu_cptrs[i] = lu_ptrs[i];
    for (std::size_t i = 0; i + 1 < n; ++i) piv_cptrs[i] = piv_ptrs[i];
    ASSERT_TRUE((keisan::try_lu_solve_batched_soa<double, std::uint16_t>(
        n, lu_cptrs.data(), piv_cptrs.data(), rhs_ptrs.data(), sol_ptrs.data(), B, scratch).ok));
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t r = 0; r < n; ++r) {
            EXPECT_LE(std::abs(sol_ptrs[r][b] - ref_tight[r * B + b]), 1e-11 * (1.0 + std::abs(ref_tight[r * B + b])));
        }
    }

    // Subnormal diagonal triggers inv_diag overflow -> solve succeeds via div fallback,
    // while LU factor marks the lane singular (matching static N <= 32 semantics).
    constexpr std::size_t sn = 2;
    constexpr std::size_t sb = 5;
    const double tiny = 1e-320;
    std::vector<double> smat(sn * sn * sb, 0.0);
    std::vector<double> srhs(sn * sb, 0.0);
    std::vector<double> ssol(sn * sb, -1.0);
    for (std::size_t b = 0; b < sb; ++b) {
        smat[0 * sb + b] = tiny;
        smat[3 * sb + b] = tiny;
        srhs[0 * sb + b] = 2.0 * tiny;
        srhs[1 * sb + b] = -3.0 * tiny;
    }
    std::vector<std::byte> sscratch(std::max(
        keisan::batched_soa_solve_scratch_size<double>(sn),
        keisan::batched_soa_lu_factor_scratch_size<double>(sn)));
    keisan::SoaDynamicBatchView<const double> smat_v(smat.data(), sn * sn, sb);
    keisan::SoaDynamicBatchView<const double> srhs_v(srhs.data(), sn, sb);
    keisan::SoaDynamicBatchView<double> ssol_v(ssol.data(), sn, sb);
    ASSERT_TRUE(keisan::try_solve_batched_soa<double>(sn, smat_v, srhs_v, ssol_v, sscratch).ok);
    for (std::size_t b = 0; b < sb; ++b) {
        EXPECT_NEAR(ssol_v[0][b], 2.0, 1e-12);
        EXPECT_NEAR(ssol_v[1][b], -3.0, 1e-12);
    }

    std::vector<double> slu(sn * sn * sb, -9.0);
    std::vector<std::size_t> spiv((sn - 1) * sb, 42U);
    keisan::SoaDynamicLuWorkspace<double> sws(slu.data(), spiv.data(), sn, sb);
    const auto slres = keisan::try_lu_factor_batched_soa<double>(smat_v, sws, sscratch);
    EXPECT_FALSE(slres.ok);
    EXPECT_EQ(slres.failed_batch_index, 0U);
    for (std::size_t i = 0; i < slu.size(); ++i) EXPECT_EQ(slu[i], -9.0);
    for (std::size_t i = 0; i < spiv.size(); ++i) EXPECT_EQ(spiv[i], 42U);
}

TEST(BatchedSoaRuntimeTest, StaticVsRuntimeParityAndNoThrowZeroSize) {
    KEISAN_CONTRACT("tensor.batched_soa.lu_accuracy", "tensor.batched_soa.overloads");
    constexpr std::size_t N = 17;
    constexpr std::size_t B = 9;
    std::vector<double> mat_buf;
    std::vector<double> rhs_buf;
    std::vector<double> ref_x_buf;
    fill_well_conditioned_system<double>(N, B, 8801, mat_buf, rhs_buf, ref_x_buf);

    std::vector<double> sol_static(N * B, 0.0);
    std::vector<double> sol_dynamic(N * B, 0.0);
    keisan::SoaBatchView<const double, N * N> smat(mat_buf.data(), B);
    keisan::SoaBatchView<const double, N> srhs(rhs_buf.data(), B);
    keisan::SoaBatchView<double, N> ssol(sol_static.data(), B);
    ASSERT_TRUE((keisan::try_solve_batched_soa<N, double>(smat, srhs, ssol).ok));

    std::vector<std::byte> scratch(keisan::batched_soa_solve_scratch_size<double>(N));
    keisan::SoaDynamicBatchView<const double> dmat(mat_buf.data(), N * N, B);
    keisan::SoaDynamicBatchView<const double> drhs(rhs_buf.data(), N, B);
    keisan::SoaDynamicBatchView<double> dsol(sol_dynamic.data(), N, B);
    ASSERT_TRUE(keisan::try_solve_batched_soa<double>(N, dmat, drhs, dsol, scratch).ok);

    for (std::size_t i = 0; i < sol_static.size(); ++i) {
        EXPECT_LE(std::abs(sol_static[i] - sol_dynamic[i]), 1e-13);
    }

    // Zero batch / zero dim are clean no-ops
    std::span<std::byte> empty_scratch{};
    EXPECT_TRUE(keisan::try_solve_batched_soa<double>(0, nullptr, nullptr, nullptr, 0, empty_scratch).ok);
    EXPECT_TRUE((keisan::try_lu_factor_batched_soa<double, std::size_t>(0, nullptr, nullptr, nullptr, 0, empty_scratch).ok));
    EXPECT_TRUE((keisan::try_lu_solve_batched_soa<double, std::size_t>(0, nullptr, nullptr, nullptr, nullptr, 0, empty_scratch).ok));
}

TEST(BatchedSoaRuntimeTest, MultiThreadedParallelDeterminismAndMinFailedIndex) {
    KEISAN_CONTRACT("tensor.batched_soa.lu_accuracy", "sparse.batched_soa.singularity");
    constexpr std::size_t n = 32;
    constexpr std::size_t B = 67;
    constexpr std::size_t threads = 4;

    std::vector<double> mat_buf;
    std::vector<double> rhs_buf;
    std::vector<double> ref_x_buf;
    fill_well_conditioned_system<double>(n, B, 9901, mat_buf, rhs_buf, ref_x_buf);

    std::vector<double> sol_ser(n * B, 0.0);
    std::vector<double> sol_par(n * B, 0.0);
    std::vector<double> lu_par(n * n * B, 0.0);
    std::vector<std::size_t> piv_par((n - 1) * B, 0);

    const std::size_t s_bytes = keisan::batched_soa_solve_scratch_size<double>(n, threads);
    const std::size_t f_bytes = keisan::batched_soa_lu_factor_scratch_size<double>(n, threads);
    const std::size_t ls_bytes = keisan::batched_soa_lu_solve_scratch_size<double>(n, threads);
    std::vector<std::byte> scratch(std::max({s_bytes, f_bytes, ls_bytes}));

    keisan::SoaDynamicBatchView<const double> mat_v(mat_buf.data(), n * n, B);
    keisan::SoaDynamicBatchView<const double> rhs_v(rhs_buf.data(), n, B);
    keisan::SoaDynamicBatchView<double> sol_ser_v(sol_ser.data(), n, B);
    keisan::SoaDynamicBatchView<double> sol_par_v(sol_par.data(), n, B);
    keisan::SoaDynamicLuWorkspace<double> ws_par(lu_par.data(), piv_par.data(), n, B);

    ASSERT_TRUE(keisan::try_solve_batched_soa<double>(n, mat_v, rhs_v, sol_ser_v, scratch, 1).ok);
    ASSERT_TRUE(keisan::try_solve_batched_soa<double>(n, mat_v, rhs_v, sol_par_v, scratch, threads).ok);
    EXPECT_EQ(sol_ser, sol_par);

    ASSERT_TRUE(keisan::try_lu_factor_batched_soa<double>(mat_v, ws_par, scratch, threads).ok);
    std::fill(sol_par.begin(), sol_par.end(), 0.0);
    ASSERT_TRUE(keisan::try_lu_solve_batched_soa<double>(ws_par, rhs_v, sol_par_v, scratch, threads).ok);
    expect_solution_matches<double>(n, B, sol_par, ref_x_buf, 1e-11);

    // Multiple failing lanes across chunks/threads -> must report exact smallest index (7)
    mat_buf[0 * B + 53] = std::numeric_limits<double>::quiet_NaN();
    mat_buf[0 * B + 19] = std::numeric_limits<double>::infinity();
    for (std::size_t r = 0; r < n; ++r) {
        mat_buf[(r * n + 0) * B + 7] = 0.0;
    }
    std::fill(sol_par.begin(), sol_par.end(), -42.0);
    const auto res = keisan::try_solve_batched_soa<double>(n, mat_v, rhs_v, sol_par_v, scratch, threads);
    EXPECT_FALSE(res.ok);
    EXPECT_EQ(res.failed_batch_index, 7U);
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t r = 0; r < n; ++r) {
            if (b == 7 || b == 19 || b == 53) {
                EXPECT_EQ(sol_par_v[r][b], -42.0);
            } else {
                const double err = std::abs(sol_par_v[r][b] - ref_x_buf[r * B + b]);
                EXPECT_LE(err, 1e-11 * (1.0 + std::abs(ref_x_buf[r * B + b])));
            }
        }
    }
}

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
TEST(BatchedSoaRuntimeTest, ThrowingWrappersAndInvalidArgs) {
    KEISAN_CONTRACT("tensor.batched_soa.overloads");
    constexpr std::size_t n = 17;
    constexpr std::size_t B = 5;
    std::vector<double> mat_buf;
    std::vector<double> rhs_buf;
    std::vector<double> ref_x_buf;
    fill_well_conditioned_system<double>(n, B, 1234, mat_buf, rhs_buf, ref_x_buf);

    std::vector<double> sol_buf(n * B, 0.0);
    keisan::SoaDynamicBatchView<const double> mat_v(mat_buf.data(), n * n, B);
    keisan::SoaDynamicBatchView<const double> rhs_v(rhs_buf.data(), n, B);
    keisan::SoaDynamicBatchView<double> sol_v(sol_buf.data(), n, B);

    // Undersized scratch throws std::invalid_argument
    std::vector<std::byte> tiny(4);
    EXPECT_THROW((void)keisan::try_solve_batched_soa<double>(n, mat_v, rhs_v, sol_v, tiny), std::invalid_argument);
    EXPECT_THROW((void)keisan::batched_soa_solve_scratch_size<double>(std::numeric_limits<std::size_t>::max()), std::length_error);
    EXPECT_THROW((void)(keisan::SoaDynamicLuWorkspace<double, std::uint8_t>::required_bytes(300, 1)), std::invalid_argument);

    // Singular matrix throws std::runtime_error from throwing wrappers
    for (std::size_t r = 0; r < n; ++r) {
        mat_buf[(r * n + 0) * B + 3] = 0.0;
    }
    std::vector<std::byte> scratch(std::max(
        keisan::batched_soa_solve_scratch_size<double>(n),
        keisan::batched_soa_lu_factor_scratch_size<double>(n)));
    EXPECT_THROW(keisan::solve_batched_soa<double>(n, mat_v, rhs_v, sol_v, scratch), std::runtime_error);
    std::vector<double> lu_buf(n * n * B, 0.0);
    std::vector<std::size_t> piv_buf((n - 1) * B, 0);
    keisan::SoaDynamicLuWorkspace<double> ws(lu_buf.data(), piv_buf.data(), n, B);
    EXPECT_THROW(keisan::lu_factor_batched_soa<double>(mat_v, ws, scratch), std::runtime_error);
}
#endif
